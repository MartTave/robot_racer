"""
Telemetry muxed into the video stream as KLV metadata (see GStreamerPipeline).

Each video frame carries one KLV packet: a private 16-byte key, a BER length,
then the value, a compact JSON object:
    {
      "v": 2, "seq": 42,                    # frame counter, to spot lost packets
      "t": 1234.567,                        # time.monotonic() on the Jetson
      "frame": [w, h], "stop_area": 0.1,    # vision frame size, setpoint
      "det":  {"age", "cx", "cy", "w", "h", "area"},  # raw detection, null if none
      "filt": {"age", "cx", "cy", "w", "h", "area"},  # filter estimate, null if lost
      "cmd":  {"throttle", "steering", "applied"}     # last command, null before the first
    }
Sizes are in pixels of the vision frame, areas a fraction of the frame like
stop_area, ages in seconds since the value was produced. throttle: from -1
(brake) to 1, steering: from -1 (full left) to 1 (full right). applied: false
if the command did not reach the motors (--motors-off, or stopped from the
gamepad).

The receiver (tools/station, src/telemetry.rs) must use the same KLV_KEY.
"""
import json
from typing import Any, Dict, Optional

from control.state_estimate import StateEstimate
from vision.detector_interface import Detection
from vision.vision_worker import VisionResult

# Private key, not registered with SMPTE. Exactly 16 bytes.
KLV_KEY = b"robot_racer.tlm1"
# Bump when the message layout changes, so the receiver can tell.
TELEMETRY_VERSION = 2


def build_telemetry(
    seq: int,
    now: float,
    vision_result: VisionResult,
    state_estimate: StateEstimate,
    stop_area: float,
    frame_width: int,
    frame_height: int,
) -> Dict[str, Any]:
    """Control loop stats as seen when one video frame is sent."""

    def box_stats(detection: Optional[Detection], timestamp: float) -> Optional[Dict[str, Any]]:
        if detection is None:
            return None
        bbox = detection.bbox
        width = bbox.x2 - bbox.x1
        height = bbox.y2 - bbox.y1
        return {
            "age": round(now - timestamp, 4),
            "cx": round((bbox.x1 + bbox.x2) / 2, 2),
            "cy": round((bbox.y1 + bbox.y2) / 2, 2),
            "w": round(width, 2),
            "h": round(height, 2),
            "area": round(width * height / (frame_width * frame_height), 5),
        }

    return {
        "v": TELEMETRY_VERSION,
        "seq": seq,
        "t": round(now, 4),
        "frame": [frame_width, frame_height],
        "stop_area": stop_area,
        "det": box_stats(vision_result.detection, vision_result.timestamp),
        "filt": box_stats(state_estimate.detection, state_estimate.timestamp),
        "cmd": command_stats(state_estimate),
    }


def command_stats(state_estimate: StateEstimate) -> Optional[Dict[str, Any]]:
    command = state_estimate.command
    if command is None:
        return None
    return {
        "throttle": round(command.speed, 4),
        "steering": round(command.steering, 4),
        "applied": state_estimate.applied,
    }


def encode_klv(message: Dict[str, Any]) -> bytes:
    """One KLV triplet: KLV_KEY, BER length, JSON value."""
    value = json.dumps(message, separators=(",", ":")).encode()
    return KLV_KEY + _ber_length(len(value)) + value


def _ber_length(length: int) -> bytes:
    """Short form below 128, otherwise long form: 0x80 | byte count, then the bytes."""
    if length < 128:
        return bytes([length])
    size = (length.bit_length() + 7) // 8
    return bytes([0x80 | size]) + length.to_bytes(size, "big")
