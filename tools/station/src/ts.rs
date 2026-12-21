//! Minimal MPEG-TS demuxer for the robot's stream: H.264 access units and
//! telemetry messages, each with its PTS.
//!
//! PSI tables are not parsed: video is recognized by its PES stream id, and
//! telemetry by its KLV key in any other PES stream.

use std::collections::HashMap;

use crate::telemetry::{self, Telemetry};

const PACKET_SIZE: usize = 188;
const SYNC_BYTE: u8 = 0x47;

pub enum Unit {
    /// One H.264 access unit (one frame), Annex B byte stream.
    Video { pts: f64, data: Vec<u8>, keyframe: bool },
    Telemetry { pts: f64, telemetry: Telemetry },
}

struct Pes {
    data: Vec<u8>,
    video: bool,
}

#[derive(Default)]
pub struct Demuxer {
    /// PES packet being reassembled, by PID
    pending: HashMap<u16, Pes>,
    /// Start of a TS packet cut at the end of the previous chunk
    partial: Vec<u8>,
}

impl Demuxer {
    /// Demuxes a chunk of the stream, of any size, and appends the complete
    /// units to `out`.
    pub fn feed(&mut self, mut bytes: &[u8], out: &mut Vec<Unit>) {
        if !self.partial.is_empty() {
            let take = (PACKET_SIZE - self.partial.len()).min(bytes.len());
            self.partial.extend_from_slice(&bytes[..take]);
            bytes = &bytes[take..];
            if self.partial.len() < PACKET_SIZE {
                return;
            }
            let packet = std::mem::take(&mut self.partial);
            self.packet(&packet, out);
        }

        while bytes.len() >= PACKET_SIZE {
            if bytes[0] != SYNC_BYTE {
                bytes = &bytes[1..]; // lost sync: look for the next packet
                continue;
            }
            let (packet, rest) = bytes.split_at(PACKET_SIZE);
            self.packet(packet, out);
            bytes = rest;
        }

        if let Some(start) = bytes.iter().position(|&b| b == SYNC_BYTE) {
            self.partial.extend_from_slice(&bytes[start..]);
        }
    }

    /// Ends the stream: outputs the units still being reassembled. Video
    /// units have no length, they normally end at the start of the next one.
    pub fn flush(&mut self, out: &mut Vec<Unit>) {
        let mut pending: Vec<_> = self.pending.drain().collect();
        pending.sort_by_key(|(pid, _)| *pid);
        for (_, pes) in pending {
            finish(pes, out);
        }
    }

    fn packet(&mut self, packet: &[u8], out: &mut Vec<Unit>) {
        let pid = (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2]);
        let unit_start = packet[1] & 0x40 != 0;
        let adaptation = (packet[3] >> 4) & 0x3;

        let mut offset = 4;
        if adaptation & 0x2 != 0 {
            offset += 1 + packet[4] as usize;
        }
        if adaptation & 0x1 == 0 || offset >= PACKET_SIZE {
            return; // no payload
        }
        let payload = &packet[offset..];

        if unit_start {
            // A new unit ends the previous one on this PID
            if let Some(previous) = self.pending.remove(&pid) {
                finish(previous, out);
            }
            if payload.len() < 4 || payload[..3] != [0, 0, 1] {
                return; // PSI table (PAT, PMT...), not a PES packet
            }
            let stream_id = payload[3];
            if (0xC0..=0xDF).contains(&stream_id) {
                return; // audio
            }
            let video = (0xE0..=0xEF).contains(&stream_id);
            self.pending.insert(pid, Pes { data: payload.to_vec(), video });
        } else if let Some(pes) = self.pending.get_mut(&pid) {
            pes.data.extend_from_slice(payload);
        } else {
            return;
        }

        // Finish now if the PES length is known and reached, rather than at
        // the next unit, one frame later.
        let pes = &self.pending[&pid];
        if pes.data.len() >= 6 {
            let length = u16::from_be_bytes([pes.data[4], pes.data[5]]) as usize;
            if length > 0 && pes.data.len() >= 6 + length {
                let mut pes = self.pending.remove(&pid).unwrap();
                pes.data.truncate(6 + length);
                finish(pes, out);
            }
        }
    }
}

fn finish(pes: Pes, out: &mut Vec<Unit>) {
    let mut data = pes.data;
    if data.len() < 14 || data[7] & 0x80 == 0 {
        return; // too short, or no PTS: cannot be placed in time
    }
    let pts = parse_pts(&data[9..14]);
    let payload_start = 9 + data[8] as usize;
    if payload_start > data.len() {
        return;
    }

    if pes.video {
        data.drain(..payload_start);
        let keyframe = is_keyframe(&data);
        out.push(Unit::Video { pts, data, keyframe });
    } else {
        for telemetry in telemetry::parse_klv(&data[payload_start..]) {
            out.push(Unit::Telemetry { pts, telemetry });
        }
    }
}

/// 33-bit PES timestamp at 90 kHz, in seconds.
fn parse_pts(b: &[u8]) -> f64 {
    let ticks = (u64::from(b[0] >> 1) & 0x07) << 30
        | u64::from(b[1]) << 22
        | u64::from(b[2] >> 1) << 15
        | u64::from(b[3]) << 7
        | u64::from(b[4] >> 1);
    ticks as f64 / 90_000.0
}

/// True if the access unit contains an IDR slice: decoding can start here.
fn is_keyframe(au: &[u8]) -> bool {
    au.windows(4)
        .any(|w| w[0] == 0 && w[1] == 0 && w[2] == 1 && w[3] & 0x1F == 5)
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// One PES packet with a PTS, split into TS packets padded with an
    /// adaptation field, as a muxer would.
    pub fn ts_packets(pid: u16, stream_id: u8, payload: &[u8], pts_ticks: u64, bounded: bool) -> Vec<u8> {
        let pts = [
            0x21 | ((pts_ticks >> 29) & 0x0E) as u8,
            (pts_ticks >> 22) as u8,
            ((pts_ticks >> 14) & 0xFE) as u8 | 1,
            (pts_ticks >> 7) as u8,
            ((pts_ticks << 1) & 0xFE) as u8 | 1,
        ];
        let mut body = vec![0x80, 0x80, 5];
        body.extend_from_slice(&pts);
        body.extend_from_slice(payload);
        let length = if bounded { body.len() } else { 0 };
        let mut pes = vec![0, 0, 1, stream_id, (length >> 8) as u8, length as u8];
        pes.extend(body);

        let mut out = Vec::new();
        for (i, chunk) in pes.chunks(184).enumerate() {
            let start = if i == 0 { 0x40 } else { 0 };
            out.extend_from_slice(&[SYNC_BYTE, start | (pid >> 8) as u8, pid as u8]);
            if chunk.len() < 184 {
                let pad = 184 - chunk.len() - 1;
                out.push(0x30);
                out.push(pad as u8);
                if pad > 0 {
                    out.push(0);
                    out.extend(std::iter::repeat_n(0xFF, pad - 1));
                }
            } else {
                out.push(0x10);
            }
            out.extend_from_slice(chunk);
        }
        out
    }

    #[test]
    fn demuxes_video_and_telemetry_in_any_chunk_size() {
        let json = br#"{"v":1,"seq":7,"t":1.0,"frame":[224,128],"stop_area":0.1,"det":null,"filt":null}"#;
        let mut klv = b"robot_racer.tlm1".to_vec();
        klv.push(json.len() as u8);
        klv.extend_from_slice(json);

        let mut idr = vec![0, 0, 0, 1, 0x67, 1, 2, 0, 0, 0, 1, 0x65];
        idr.resize(700, 0xAB);
        let mut stream = Vec::new();
        stream.extend(ts_packets(0x100, 0xE0, &idr, 90_000, false));
        stream.extend(ts_packets(0x101, 0xFC, &klv, 90_000, true));
        stream.extend(ts_packets(0x100, 0xE0, &[0, 0, 0, 1, 0x41, 9], 93_000, false));

        for chunk_size in [1316, 100, 7] {
            let mut demuxer = Demuxer::default();
            let mut units = Vec::new();
            for chunk in stream.chunks(chunk_size) {
                demuxer.feed(chunk, &mut units);
            }
            demuxer.flush(&mut units);

            let summary: Vec<_> = units
                .iter()
                .map(|u| match u {
                    Unit::Video { pts, data, keyframe } => format!("v {pts} {} {keyframe}", data.len()),
                    Unit::Telemetry { pts, telemetry } => format!("t {pts} {}", telemetry.seq),
                })
                .collect();
            // The telemetry has a length, so it ends before the first frame,
            // which only ends when the next one starts.
            assert_eq!(summary, ["t 1 7", "v 1 700 true", "v 1.0333333333333334 6 false"]);
        }
    }
}
