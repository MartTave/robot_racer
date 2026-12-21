//! Telemetry sent by the robot, one KLV packet per video frame.
//! See src/telemetry/telemetry.py for the format.

use serde::Deserialize;

/// Private key of the telemetry KLV packets. Must match the robot.
const KLV_KEY: &[u8; 16] = b"robot_racer.tlm1";

#[derive(Clone, Debug, Deserialize)]
pub struct Telemetry {
    /// Counts the packets, to spot lost ones.
    pub seq: u64,
    /// Width and height of the vision frame, in pixels.
    pub frame: [f64; 2],
    /// Setpoint: the car stops when the box covers this fraction of the frame.
    pub stop_area: f64,
    /// Raw detection, None if nothing was detected.
    pub det: Option<BoxStats>,
    /// Filter estimate used by the controller, None if the target is lost.
    pub filt: Option<BoxStats>,
    /// Last command of the controller. None before the first one, and in
    /// recordings made before commands were sent.
    pub cmd: Option<Command>,
}

/// What the controller asks of the car.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct Command {
    /// From -1 (brake) to 1 (full speed forward)
    pub throttle: f64,
    /// From -1 (full left) to 1 (full right)
    pub steering: f64,
    /// False if it did not reach the motors: --motors-off, or stopped from
    /// the gamepad
    pub applied: bool,
}

/// A bounding box. Positions in pixels of the vision frame. Its width and
/// height are also sent, but not shown: the area already gives them.
#[derive(Clone, Copy, Debug, Deserialize)]
pub struct BoxStats {
    /// Seconds since this value was produced.
    pub age: f64,
    pub cx: f64,
    pub cy: f64,
    /// Fraction of the frame, like stop_area.
    pub area: f64,
}

/// The values plotted, one panel each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Field {
    Area,
    Age,
    CenterX,
    CenterY,
}

impl Field {
    /// In display order.
    pub const ALL: [Field; 4] = [Field::Area, Field::Age, Field::CenterX, Field::CenterY];

    pub fn get(self, stats: &BoxStats) -> f64 {
        match self {
            Field::Area => stats.area,
            Field::Age => stats.age,
            Field::CenterX => stats.cx,
            Field::CenterY => stats.cy,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Field::Area => "Box area (fraction of the frame)",
            Field::Age => "Age (s)",
            Field::CenterX => "Center x (px)",
            Field::CenterY => "Center y (px)",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Field::Area => "area",
            Field::Age => "age",
            Field::CenterX => "center x",
            Field::CenterY => "center y",
        }
    }

    pub fn format(self, value: f64) -> String {
        match self {
            Field::Area => format!("{value:.4}"),
            Field::Age => format!("{:.0} ms", value * 1000.0),
            _ => format!("{value:.1} px"),
        }
    }

    /// Reference line drawn on the panel: the setpoint or the frame center.
    pub fn reference(self, telemetry: &Telemetry) -> Option<f64> {
        match self {
            Field::Area => Some(telemetry.stop_area),
            Field::CenterX => Some(telemetry.frame[0] / 2.0),
            Field::CenterY => Some(telemetry.frame[1] / 2.0),
            _ => None,
        }
    }
}

/// Every telemetry message found in the payload of one data PES packet.
/// Searches for the key rather than expecting it first: some muxers put a
/// metadata access unit header before it.
pub fn parse_klv(payload: &[u8]) -> Vec<Telemetry> {
    let mut messages = Vec::new();
    let mut start = 0;
    while let Some(found) = find(&payload[start..], KLV_KEY) {
        let key_end = start + found + KLV_KEY.len();
        let Some((length, value_start)) = ber_length(payload, key_end) else {
            break;
        };
        let Some(value) = payload.get(value_start..value_start + length) else {
            break; // truncated
        };
        if let Ok(message) = serde_json::from_slice(value) {
            messages.push(message);
        }
        start = value_start + length;
    }
    messages
}

/// Returns the length and the offset of the value.
fn ber_length(data: &[u8], offset: usize) -> Option<(usize, usize)> {
    let first = *data.get(offset)?;
    if first < 0x80 {
        return Some((first as usize, offset + 1));
    }
    let size = (first & 0x7F) as usize;
    let bytes = data.get(offset + 1..offset + 1 + size)?;
    let length = bytes.iter().fold(0usize, |acc, &b| (acc << 8) | b as usize);
    Some((length, offset + 1 + size))
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn klv(json: &str) -> Vec<u8> {
        let mut out = KLV_KEY.to_vec();
        let len = json.len();
        if len < 128 {
            out.push(len as u8);
        } else {
            out.extend_from_slice(&[0x82, (len >> 8) as u8, len as u8]);
        }
        out.extend_from_slice(json.as_bytes());
        out
    }

    #[test]
    fn parses_short_and_long_lengths_and_commands() {
        let short = r#"{"v":1,"seq":1,"t":2.0,"frame":[224,128],"stop_area":0.1,"det":null,"filt":null}"#;
        let long = format!(
            r#"{{"v":1,"seq":2,"t":2.0,"frame":[224,128],"stop_area":0.1,"pad":"{}","det":{{"age":0.01,"cx":30,"cy":50.5,"w":40,"h":60,"area":0.08}},"filt":null}}"#,
            "x".repeat(200)
        );
        let mut payload = vec![0, 0, 0, 0, 0]; // metadata AU header
        payload.extend(klv(short));
        payload.extend(klv(&long));

        let with_command = r#"{"v":2,"seq":3,"t":2.0,"frame":[224,128],"stop_area":0.1,"det":null,"filt":null,"cmd":{"throttle":-0.8,"steering":0.25,"applied":false}}"#;
        payload.extend(klv(with_command));

        let messages = parse_klv(&payload);
        assert_eq!(messages.len(), 3);
        assert!(messages[0].cmd.is_none(), "version 1 messages have no command");
        let cmd = messages[2].cmd.unwrap();
        assert_eq!((cmd.throttle, cmd.steering, cmd.applied), (-0.8, 0.25, false));
        assert_eq!(messages[0].seq, 1);
        assert!(messages[0].det.is_none());
        assert_eq!(messages[1].det.unwrap().cy, 50.5);
    }
}
