//! H.264 decoding with OpenH264, in background threads: one follows the live
//! stream, the other decodes any frame of a session on request.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;

use eframe::egui::{self, ColorImage};
use openh264::decoder::{DecodedYUV, Decoder};
use openh264::formats::YUVSource;

use crate::session::VideoFrame;

/// Decoded frames kept for review, so that going back and forth is instant.
/// 720p RGBA: 3.7 MB each.
const REVIEW_CACHE_SIZE: usize = 24;

fn to_image(yuv: &DecodedYUV<'_>) -> ColorImage {
    let (width, height) = yuv.dimensions();
    let mut rgba = vec![0; width * height * 4];
    yuv.write_rgba8(&mut rgba);
    ColorImage::from_rgba_unmultiplied([width, height], &rgba)
}

/// The latest decoded image, shared with the UI.
pub type Slot<T> = Arc<Mutex<Option<T>>>;

// ---------------------------------------
// Live stream
// ---------------------------------------

/// One access unit of the live stream.
pub struct LiveUnit {
    pub data: Vec<u8>,
    pub keyframe: bool,
}

/// Decodes the live stream and puts the newest image in `output`.
pub fn spawn_live_decoder(ctx: egui::Context, output: Slot<ColorImage>) -> Sender<LiveUnit> {
    let (sender, receiver) = mpsc::channel::<LiveUnit>();
    thread::Builder::new()
        .name("live decoder".into())
        .spawn(move || {
            let mut decoder: Option<Decoder> = None;
            while let Ok(first) = receiver.recv() {
                // Decode everything pending, but convert only the newest
                // image: all frames are needed to decode the next ones.
                let mut batch = vec![first];
                batch.extend(receiver.try_iter());
                let last = batch.len() - 1;

                for (i, unit) in batch.into_iter().enumerate() {
                    if decoder.is_none() {
                        if !unit.keyframe {
                            continue; // cannot start decoding here
                        }
                        decoder = Decoder::new().ok();
                    }
                    let Some(active) = decoder.as_mut() else { continue };
                    match active.decode(&unit.data) {
                        Ok(Some(yuv)) if i == last => {
                            *output.lock().unwrap() = Some(to_image(&yuv));
                            ctx.request_repaint();
                        }
                        Ok(_) => {}
                        // Corrupted, e.g. lost packets: restart at the next keyframe
                        Err(_) => decoder = None,
                    }
                }
            }
        })
        .expect("cannot start the live decoder thread");
    sender
}

// ---------------------------------------
// Review: any frame on request
// ---------------------------------------

/// Decodes the requested frame of a session in the background. Only the
/// latest request matters: older ones are skipped.
pub struct FrameDecoder {
    requests: Sender<usize>,
    output: Slot<(usize, Arc<ColorImage>)>,
}

impl FrameDecoder {
    pub fn new(frames: Vec<VideoFrame>, ctx: egui::Context) -> Self {
        let (requests, receiver) = mpsc::channel();
        let output: Slot<(usize, Arc<ColorImage>)> = Arc::default();
        let worker_output = output.clone();
        thread::Builder::new()
            .name("review decoder".into())
            .spawn(move || ReviewWorker::new(frames).run(receiver, worker_output, ctx))
            .expect("cannot start the review decoder thread");
        Self { requests, output }
    }

    pub fn request(&self, index: usize) {
        let _ = self.requests.send(index);
    }

    /// The last frame decoded since the previous call, if any.
    pub fn take(&self) -> Option<(usize, Arc<ColorImage>)> {
        self.output.lock().unwrap().take()
    }
}

struct ReviewWorker {
    frames: Vec<VideoFrame>,
    /// Indexes of the keyframes, sorted
    keyframes: Vec<usize>,
    decoder: Option<Decoder>,
    /// Last frame given to the decoder: the next one can follow cheaply
    position: Option<usize>,
    cache: VecDeque<(usize, Arc<ColorImage>)>,
}

impl ReviewWorker {
    fn new(frames: Vec<VideoFrame>) -> Self {
        let keyframes = (0..frames.len()).filter(|&i| frames[i].keyframe).collect();
        Self { frames, keyframes, decoder: None, position: None, cache: VecDeque::new() }
    }

    fn run(mut self, requests: Receiver<usize>, output: Slot<(usize, Arc<ColorImage>)>, ctx: egui::Context) {
        while let Ok(mut index) = requests.recv() {
            // Skip to the latest request
            if let Some(latest) = requests.try_iter().last() {
                index = latest;
            }
            if index >= self.frames.len() {
                continue;
            }
            if let Some(image) = self.decode(index) {
                *output.lock().unwrap() = Some((index, image));
                ctx.request_repaint();
            }
        }
    }

    fn decode(&mut self, index: usize) -> Option<Arc<ColorImage>> {
        if let Some((_, image)) = self.cache.iter().find(|(i, _)| *i == index) {
            return Some(image.clone());
        }

        // Each frame depends on the previous ones, back to a keyframe. Go
        // on from the current position if it is on the way, otherwise
        // restart at the keyframe.
        let keyframe = self.keyframes[self.keyframes.partition_point(|&k| k <= index).saturating_sub(1)];
        let start = match self.position {
            Some(p) if self.decoder.is_some() && p >= keyframe && p < index => p + 1,
            _ => {
                self.decoder = Some(Decoder::new().ok()?);
                keyframe
            }
        };

        let mut image = None;
        for i in start..=index {
            let decoder = self.decoder.as_mut()?;
            self.position = Some(i);
            match decoder.decode(&self.frames[i].data) {
                Ok(Some(yuv)) if i == index => image = Some(Arc::new(to_image(&yuv))),
                Ok(_) => {}
                Err(_) => {
                    self.decoder = None;
                    self.position = None;
                    return None;
                }
            }
        }

        if let Some(image) = &image {
            if self.cache.len() == REVIEW_CACHE_SIZE {
                self.cache.pop_front();
            }
            self.cache.push_back((index, image.clone()));
        }
        image
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::session::Session;

    /// Decodes a real recording: `STATION_TEST_TS=path cargo test --release -- --ignored`.
    /// Random access must give exactly the frames of a sequential decode.
    #[test]
    #[ignore = "needs a recording, see STATION_TEST_TS"]
    fn random_access_matches_sequential_decoding() {
        let path = std::env::var("STATION_TEST_TS").expect("set STATION_TEST_TS");
        let session = Session::load(path.as_ref()).unwrap();
        let count = session.frames.len();

        let mut sequential = ReviewWorker::new(session.frames.clone());
        let start = std::time::Instant::now();
        let reference: Vec<_> = (0..count).map(|i| sequential.decode(i).expect("decodes")).collect();
        let per_frame = start.elapsed() / count as u32;
        println!("{count} frames of {:?}, {per_frame:?} per frame sequentially", reference[0].size);

        let mut random = ReviewWorker::new(session.frames.clone());
        let order = [count - 1, 0, count / 2, count / 2 - 1, 45, 44, 46, 300 % count, 29, 30, 31, 151];
        for index in order {
            let start = std::time::Instant::now();
            let image = random.decode(index).unwrap();
            assert!(image.pixels == reference[index].pixels, "frame {index} differs");
            println!("frame {index:3}: {:?}", start.elapsed());
        }
    }
}
