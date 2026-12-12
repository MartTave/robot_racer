import queue
import threading
import traceback
from typing import TYPE_CHECKING, Deque, Optional

from vision.detector_interface import Detection, Detector

if TYPE_CHECKING:
    # Only for the type hint: importing it for real requires GStreamer.
    from camera.gstreamer_pipeline import GStreamerPipeline


class VisionWorker:
    """
    Runs a detector on the newest camera frame in a background thread.

    Each result is appended to detections, a deque(maxlen=1) that therefore
    only holds the latest one: None if nothing was found in the frame.
    Consumers read detections[-1] and must never remove it. They should also
    check the timestamp, which stops advancing if the vision stalls.
    """

    def __init__(
        self,
        pipeline: "GStreamerPipeline",
        detector: Detector,
        detections: Deque[Optional[Detection]],
    ) -> None:
        self.pipeline = pipeline
        self.detector = detector
        self.detections = detections
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def _run(self) -> None:
        try:
            while not self.stop_event.is_set():
                try:
                    frame = self.pipeline.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                detection = self.detector.detect(frame.image, frame.timestamp)
                self.detections.append(detection)
        except Exception:
            # Don't keep running without vision: make pipeline.run() return.
            traceback.print_exc()
            self.pipeline.running = False
