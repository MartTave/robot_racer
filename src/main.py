import argparse
import signal
from collections import deque
from typing import Deque

from camera.gstreamer_pipeline import GStreamerPipeline
from control.car_controller import CarController
from control.state_estimate import StateEstimate
from vision.qr_detector import QRDetector
from vision.vision_worker import VisionResult, VisionWorker

# QR codes need more detail than the 224x128 frames used by the CNN.
# Larger: detected from further away. Smaller: faster detection.
QR_FRAME_WIDTH = 960
QR_FRAME_HEIGHT = 540


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect QR codes and stream the annotated camera video"
    )
    parser.add_argument("--host", default="192.168.1.100",
                        help="IP address that receives the video stream")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--steering-off", action="store_true",
                        help="keep the wheels straight")
    parser.add_argument("--motors-off", action="store_true",
                        help="run everything but do not move the car")
    args = parser.parse_args()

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
        vision_width=QR_FRAME_WIDTH,
        vision_height=QR_FRAME_HEIGHT,
    )
    worker = VisionWorker(pipeline, QRDetector(), model_detections)
    controller = CarController(
        model_detections,
        state_estimates,
        frame_width=QR_FRAME_WIDTH,
        frame_height=QR_FRAME_HEIGHT,
        steering_off=args.steering_off,
        motors_off=args.motors_off,
        control_period_ms=20,
    )

    # Exit like Ctrl+C if the process is killed or the SSH connection drops.
    # Otherwise the motors would keep running with their last command.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGHUP, signal.default_int_handler)

    try:
        worker.start()
        controller.start()
        pipeline.run()  # blocks until Ctrl+C or an error
    finally:
        controller.stop()
        worker.stop()


if __name__ == "__main__":
    main()
