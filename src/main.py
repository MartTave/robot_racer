import argparse
import signal
from collections import deque
from typing import Deque, Tuple

from camera.gstreamer_pipeline import GStreamerPipeline
from control.gamepad import Gamepad
from control.run_and_stop import RunAndStop
from control.state_estimate import StateEstimate
from control.target_tracker import TargetTracker
from vision.detector_interface import Detector
from vision.vision_worker import VisionResult, VisionWorker

# QR codes need more detail than the small images used by the CNN.
# Larger: detected from further away. Smaller: faster detection.
QR_FRAME_WIDTH = 960
QR_FRAME_HEIGHT = 540


def create_detector(name: str) -> Tuple[Detector, int, int]:
    """Returns the detector and the width and height of the frames it needs."""
    # Imported here so that the QR detector can run without TensorRT and CUDA
    if name == "target":
        from vision.target_detector import FRAME_HEIGHT, FRAME_WIDTH, TargetDetector

        return TargetDetector(), FRAME_WIDTH, FRAME_HEIGHT

    from vision.qr_detector import QRDetector

    return QRDetector(), QR_FRAME_WIDTH, QR_FRAME_HEIGHT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Drive using a target or a QR code and stream the annotated camera video",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--host", default="192.168.1.100",
                        help="IP address that receives the video stream (MPEG-TS over\n"
                             "UDP, with the telemetry as a KLV data stream)")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--detector", choices=["target", "qr"], default="target",
                        help="object to detect: target (CNN) or QR code (default: target)")
    parser.add_argument("--mode", choices=["target_tracker", "steering_off", "run_and_stop"],
                        default="target_tracker",
                        help="target_tracker: follow the object (default)\n"
                             "steering_off: same, but keep the wheels straight\n"
                             "run_and_stop: drive straight at a fixed speed, stop when\n"
                             "the object is detected")
    parser.add_argument("--motors-off", action="store_true",
                        help="run everything but do not move the car")
    parser.add_argument("--stop-area", type=float, default=0.05,
                        help="stop when the object covers this fraction of the frame\n"
                             "(default: 0.05). Also sent in the telemetry.")
    parser.add_argument("--steering-offset", type=float, default=0.0,
                        help="trim of the steering, added to every command so that\n"
                             "0 drives straight, from -1 to 1 (default: 0). Find it\n"
                             "with --mode run_and_stop.")
    args = parser.parse_args()

    # Before starting the camera and the motors: loading the CNN takes a while
    detector, frame_width, frame_height = create_detector(args.detector)

    # Latest vision result: written by the vision worker, read by everyone else.
    # Starts with an infinitely old, empty result so that it is never empty.
    model_detections: Deque[VisionResult] = deque(
        [VisionResult(timestamp=float("-inf"), detection=None)], maxlen=1
    )

    # Latest state estimate: written by the controller, drawn on the video.
    state_estimates: Deque[StateEstimate] = deque(
        [StateEstimate(timestamp=float("-inf"), detection=None)], maxlen=1
    )

    pipeline = GStreamerPipeline(
        model_detections,
        state_estimates,
        host=args.host,
        port=args.port,
        vision_width=frame_width,
        vision_height=frame_height,
        stop_area=args.stop_area,
    )
    worker = VisionWorker(pipeline, detector, model_detections)
    controller_class = RunAndStop if args.mode == "run_and_stop" else TargetTracker
    controller = controller_class(
        model_detections,
        state_estimates,
        frame_width=frame_width,
        frame_height=frame_height,
        stop_area=args.stop_area,
        steering_off=args.mode == "steering_off",
        steering_offset=args.steering_offset,
        motors_off=args.motors_off,
        control_period_ms=20,
    )

    # X button: stop / start the motors. They also stop if the gamepad is lost.
    gamepad = Gamepad(
        on_x_pressed=controller.toggle_motors,
        on_disconnected=controller.force_stop,
    )

    # Exit like Ctrl+C if the process is killed or the SSH connection drops.
    # Otherwise the motors would keep running with their last command.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)

    try:
        worker.start()
        controller.start()
        gamepad.start()
        pipeline.run()  # blocks until Ctrl+C or an error
    finally:
        controller.stop()
        worker.stop()
        gamepad.stop()


if __name__ == "__main__":
    main()
