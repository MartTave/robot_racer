//! A recorded session: the raw MPEG-TS stream as received, plus its frames
//! and telemetry, demuxed for review.
//!
//! Saved as the raw .ts stream: it also plays in VLC, and
//! tools/telemetry_receiver.py --file reads it.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Context as _;
use chrono::{DateTime, Local};

use crate::telemetry::Telemetry;
use crate::ts::{Demuxer, Unit};

/// Telemetry further than this from a frame does not belong to it.
const MAX_TELEMETRY_OFFSET: f64 = 0.02;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone)]
pub struct VideoFrame {
    pub pts: f64,
    pub keyframe: bool,
    pub data: Arc<[u8]>,
}

#[derive(Clone)]
pub struct TelemetryPoint {
    pub pts: f64,
    pub telemetry: Telemetry,
}

pub struct Session {
    /// Unique per session, to reset per-session UI state such as the zoom.
    pub id: u64,
    pub started: DateTime<Local>,
    /// The stream as received, saved as is
    raw: Vec<u8>,
    /// From the first keyframe on: frames before it cannot be decoded
    pub frames: Vec<VideoFrame>,
    /// Sorted by PTS
    pub telemetry: Vec<TelemetryPoint>,
    /// Where it was last saved or opened from
    pub path: Option<PathBuf>,
    /// False if the session has never been written to disk
    pub saved: bool,
    demuxer: Demuxer,
    units: Vec<Unit>,
}

impl Session {
    pub fn new() -> Self {
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            started: Local::now(),
            raw: Vec::new(),
            frames: Vec::new(),
            telemetry: Vec::new(),
            path: None,
            saved: false,
            demuxer: Demuxer::default(),
            units: Vec::new(),
        }
    }

    /// Appends a chunk of the stream, as received.
    pub fn push(&mut self, bytes: &[u8]) {
        self.raw.extend_from_slice(bytes);
        let mut units = std::mem::take(&mut self.units);
        self.demuxer.feed(bytes, &mut units);
        self.add_units(&mut units);
        self.units = units;
    }

    /// Ends the recording: keeps the last frame, still being reassembled.
    pub fn finish(&mut self) {
        let mut units = Vec::new();
        self.demuxer.flush(&mut units);
        self.add_units(&mut units);
        self.telemetry.sort_by(|a, b| a.pts.total_cmp(&b.pts));
    }

    fn add_units(&mut self, units: &mut Vec<Unit>) {
        for unit in units.drain(..) {
            match unit {
                Unit::Video { pts, data, keyframe } => {
                    if self.frames.is_empty() && !keyframe {
                        continue;
                    }
                    self.frames.push(VideoFrame { pts, keyframe, data: data.into() });
                }
                Unit::Telemetry { pts, telemetry } => {
                    self.telemetry.push(TelemetryPoint { pts, telemetry });
                }
            }
        }
    }

    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        let mut session = Self::new();
        session.push(&bytes);
        session.finish();
        if session.frames.is_empty() {
            anyhow::bail!("no decodable video in {}", path.display());
        }
        session.path = Some(path.to_owned());
        session.saved = true;
        if let Ok(modified) = std::fs::metadata(path).and_then(|m| m.modified()) {
            session.started = modified.into();
        }
        Ok(session)
    }

    pub fn save(&mut self, path: &Path) -> anyhow::Result<()> {
        std::fs::write(path, &self.raw).with_context(|| format!("cannot write {}", path.display()))?;
        self.path = Some(path.to_owned());
        self.saved = true;
        Ok(())
    }

    pub fn default_file_name(&self) -> String {
        self.started.format("session_%Y-%m-%d_%H-%M-%S.ts").to_string()
    }

    pub fn name(&self) -> String {
        match &self.path {
            Some(path) => path.file_name().map_or_else(
                || path.display().to_string(),
                |name| name.to_string_lossy().into_owned(),
            ),
            None => format!("recording of {}", self.started.format("%H:%M:%S")),
        }
    }

    pub fn size_bytes(&self) -> usize {
        self.raw.len()
    }

    /// PTS of the first frame: time 0 of the session.
    pub fn t0(&self) -> f64 {
        self.frames.first().map_or(0.0, |f| f.pts)
    }

    pub fn duration(&self) -> f64 {
        match (self.frames.first(), self.frames.last()) {
            (Some(first), Some(last)) => last.pts - first.pts,
            _ => 0.0,
        }
    }

    /// Time of a frame, in seconds since the start of the session.
    pub fn frame_time(&self, index: usize) -> f64 {
        self.frames[index].pts - self.t0()
    }

    /// Index of the last frame shown at `time` (seconds since the start).
    pub fn frame_at(&self, time: f64) -> usize {
        let pts = self.t0() + time;
        self.frames.partition_point(|f| f.pts <= pts).saturating_sub(1)
    }

    /// The telemetry sent with a frame: same PTS, give or take rounding.
    pub fn telemetry_for_frame(&self, index: usize) -> Option<&Telemetry> {
        let pts = self.frames.get(index)?.pts;
        let after = self.telemetry.partition_point(|p| p.pts < pts);
        [after.checked_sub(1), Some(after)]
            .into_iter()
            .flatten()
            .filter_map(|i| self.telemetry.get(i))
            .min_by(|a, b| (a.pts - pts).abs().total_cmp(&(b.pts - pts).abs()))
            .filter(|p| (p.pts - pts).abs() <= MAX_TELEMETRY_OFFSET)
            .map(|p| &p.telemetry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ts::tests::ts_packets;

    fn klv(seq: u64) -> Vec<u8> {
        let json = format!(
            r#"{{"v":1,"seq":{seq},"t":1.0,"frame":[224,128],"stop_area":0.1,"det":null,"filt":null}}"#
        );
        let mut out = b"robot_racer.tlm1".to_vec();
        out.push(json.len() as u8);
        out.extend_from_slice(json.as_bytes());
        out
    }

    #[test]
    fn skips_frames_before_the_first_keyframe_and_matches_telemetry() {
        let mut stream = Vec::new();
        for i in 0..4u64 {
            let nal = if i == 1 { 0x65 } else { 0x41 }; // keyframe at 1
            stream.extend(ts_packets(0x100, 0xE0, &[0, 0, 0, 1, nal, 0], 90_000 + i * 3000, false));
            stream.extend(ts_packets(0x101, 0xFC, &klv(i), 90_000 + i * 3000, true));
        }

        let mut session = Session::new();
        for chunk in stream.chunks(1316) {
            session.push(chunk);
        }
        session.finish();

        assert_eq!(session.frames.len(), 3);
        assert!(session.frames[0].keyframe);
        assert_eq!(session.telemetry.len(), 4);
        assert_eq!(session.telemetry_for_frame(0).unwrap().seq, 1);
        assert_eq!(session.telemetry_for_frame(2).unwrap().seq, 3);
        assert_eq!(session.frame_at(0.05), 1);
        assert!((session.duration() - 2.0 / 30.0).abs() < 1e-9);
    }

    #[test]
    fn saved_sessions_reopen_identical() {
        let mut stream = Vec::new();
        for i in 0..60u64 {
            let nal = if i % 30 == 0 { 0x65 } else { 0x41 };
            stream.extend(ts_packets(0x100, 0xE0, &[0, 0, 0, 1, nal, i as u8], 90_000 + i * 3000, false));
            stream.extend(ts_packets(0x101, 0xFC, &klv(i), 90_000 + i * 3000, true));
        }
        let mut recorded = Session::new();
        for chunk in stream.chunks(1316) {
            recorded.push(chunk);
        }
        recorded.finish();
        assert!(!recorded.saved);

        let path = std::env::temp_dir().join(format!("racer_station_test_{}.ts", std::process::id()));
        recorded.save(&path).unwrap();
        assert!(recorded.saved);
        let reopened = Session::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert!(reopened.saved);
        assert_eq!(reopened.frames.len(), 60);
        assert_eq!(reopened.telemetry.len(), 60);
        for (a, b) in recorded.frames.iter().zip(&reopened.frames) {
            assert_eq!((a.pts, a.keyframe, &a.data), (b.pts, b.keyframe, &b.data));
        }
    }
}
