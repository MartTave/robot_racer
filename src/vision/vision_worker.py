import queue
import threading
import traceback


class VisionWorker:
    """Runs a detector on the newest camera frame in a background thread."""

    def __init__(self, pipeline, detector):
        self.pipeline = pipeline
        self.detector = detector
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    def _run(self):
        try:
            while not self.stop_event.is_set():
                try:
                    data = self.pipeline.frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                detections = self.detector.detect(data["frame"])
                self.pipeline.update_detections(detections, data["timestamp"])
        except Exception:
            # Don't keep running without vision: make pipeline.run() return.
            traceback.print_exc()
            self.pipeline.running = False
