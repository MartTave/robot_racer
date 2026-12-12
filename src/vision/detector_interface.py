class Detector:
    """Interface shared by all vision detectors."""

    def detect(self, frame):
        """
        Detect objects in one BGR uint8 frame of shape (height, width, 3).

        Returns a list of dicts, empty if nothing was found:
            "bbox":       (x1, y1, x2, y2) in pixels of the given frame
            "label":      text drawn on the video overlay
            "confidence": float from 0 to 1 (optional)
        Detectors may add further keys.
        """
        raise NotImplementedError
