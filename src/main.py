import argparse
import signal
from collections import deque
from typing import Deque, Tuple

from camera.gstreamer_pipeline import GStreamerPipeline
from control.car_controller import CarController
from control.gamepad import Gamepad
from control.state_estimate import StateEstimate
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
        description="Follow a target or a QR code and stream the annotated camera video"
    )
    parser.add_argument("--host", default="192.168.1.100",
                        help="IP address that receives the video stream")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--detector", choices=["target", "qr"], default="target",
                        help="object to follow: target (CNN) or QR code (default: target)")
    parser.add_argument("--steering-off", action="store_true",
                        help="keep the wheels straight")
    parser.add_argument("--motors-off", action="store_true",
                        help="run everything but do not move the car")
    args = parser.parse_args()

    # Before starting the camera and the motors: loading the CNN takes a while
    detector, frame_width, frame_height = create_detector(args.detector)

    # Latest vision result: written by the vision worker, read by everyone else.
    # Starts with an infinitely old, empty result so that it is never empty.
    model_detections: Deque[VisionResult] = deque(
        [VisionResult(timestamp=float("-inf"), detection=None)], maxlen=1
    )

    # Latest state estimate: written by the car controller, drawn on the video.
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
    )
    worker = VisionWorker(pipeline, detector, model_detections)
    controller = CarController(
        model_detections,
        state_estimates,
        frame_width=frame_width,
        frame_height=frame_height,
        steering_off=args.steering_off,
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
