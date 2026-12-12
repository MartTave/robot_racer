import argparse

from camera.gstreamer_pipeline import GStreamerPipeline
from vision.qr_detector import QRDetector
from vision.vision_worker import VisionWorker

# QR codes need more detail than the 224x128 frames used by the CNN.
# Larger: readable from further away. Smaller: faster detection.
QR_FRAME_WIDTH = 960
QR_FRAME_HEIGHT = 540


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect QR codes and stream the annotated camera video"
    )
    parser.add_argument("--host", default="192.168.1.100",
                        help="IP address that receives the video stream")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    pipeline = GStreamerPipeline(
        host=args.host,
        port=args.port,
        vision_width=QR_FRAME_WIDTH,
        vision_height=QR_FRAME_HEIGHT,
    )
    worker = VisionWorker(pipeline, QRDetector())

    worker.start()
    try:
        pipeline.run()  # blocks until Ctrl+C or an error
    finally:
        worker.stop()


if __name__ == "__main__":
    main()
