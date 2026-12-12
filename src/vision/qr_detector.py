from typing import Optional

import cv2
import numpy as np

from vision.detector_interface import BoundingBox, Detection, Detector


class QRDetector(Detector):
    """Finds one QR code per frame using OpenCV."""

    def __init__(self) -> None:
        self.detector = cv2.QRCodeDetector()

    def detect(self, image: np.ndarray, timestamp: float) -> Optional[Detection]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        try:
            text, points, _ = self.detector.detectAndDecode(gray)
        except cv2.error:
            # Some OpenCV versions raise on degenerate QR candidates.
            return None

        if points is None or len(points) == 0:
            return None

        # The array layout differs between OpenCV versions.
        corners = points.reshape(-1, 2)
        x1, y1 = corners.min(axis=0)
        x2, y2 = corners.max(axis=0)

        return Detection(
            timestamp=timestamp,
            bbox=BoundingBox(float(x1), float(y1), float(x2), float(y2)),
            label=text or "QR (unreadable)",
            text=text,
            corners=[(float(x), float(y)) for x, y in corners],
        )
