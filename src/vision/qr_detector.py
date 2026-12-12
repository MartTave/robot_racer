import cv2

from vision.detector_interface import Detector


class QRDetector(Detector):
    """Finds one QR code per frame using OpenCV."""

    def __init__(self):
        self.detector = cv2.QRCodeDetector()

    def detect(self, frame):
        """
        Returns at most one detection, with two extra keys:
            "text":    decoded content, "" if the code was found but not readable
            "corners": the four (x, y) corners of the code
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        try:
            text, points, _ = self.detector.detectAndDecode(gray)
        except cv2.error:
            # Some OpenCV versions raise on degenerate QR candidates.
            return []

        if points is None or len(points) == 0:
            return []

        # The array layout differs between OpenCV versions.
        corners = points.reshape(-1, 2)
        x1, y1 = corners.min(axis=0)
        x2, y2 = corners.max(axis=0)

        return [{
            "bbox": (float(x1), float(y1), float(x2), float(y2)),
            "label": text or "QR (unreadable)",
            "text": text,
            "corners": [(float(x), float(y)) for x, y in corners],
        }]
