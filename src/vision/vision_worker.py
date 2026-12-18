import queue
import threading
import traceback
from collections import deque
from typing import TYPE_CHECKING, Deque, NamedTuple, Optional

from vision.detector_interface import Detection, Detector

if TYPE_CHECKING:
    # Only for the type hint: importing it for real requires GStreamer.
    from camera.gstreamer_pipeline import GStreamerPipeline

# Number of frames used to estimate the sample rate. Higher: steadier value,
# but slower to change.
SAMPLE_RATE_WINDOW = 15


class VisionResult(NamedTuple):
    """Outcome of one processed frame, published even if nothing was found."""

    timestamp: float  # time.monotonic() when the frame was received
    detection: Optional[Detection]  # None if nothing was found
    # Frames processed per second, None until two frames have been processed
    sample_rate: Optional[float] = None


class VisionWorker:
    """
    Runs a detector on the newest camera frame in a background thread.

    Each result is appended to model_detections, a deque(maxlen=1) that therefore only
    holds the latest one. Consumers read model_detections[-1] and must never remove it.
    They should also check the timestamp, which stops advancing if the vision
    stalls.
    """

    def __init__(
        self,
        pipeline: "GStreamerPipeline",
        detector: Detector,
        model_detections: Deque[VisionResult],
    ) -> None:
        self.pipeline = pipeline
        self.detector = detector
        self.model_detections = model_detections
        # Timestamps of the last processed frames
        self.timestamps: Deque[float] = deque(maxlen=SAMPLE_RATE_WINDOW)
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

                detection = self.detector.detect(frame.image)
                self.timestamps.append(frame.timestamp)
                self.model_detections.append(
                    VisionResult(frame.timestamp, detection, self._sample_rate())
                )
        except Exception:
            # Don't keep running without vision: make pipeline.run() return.
            traceback.print_exc()
            self.pipeline.running = False

    def _sample_rate(self) -> Optional[float]:
        """Average rate of the last processed frames, per second."""
        duration = self.timestamps[-1] - self.timestamps[0]
        if duration <= 0:
            return None  # only one frame so far
        return (len(self.timestamps) - 1) / duration
