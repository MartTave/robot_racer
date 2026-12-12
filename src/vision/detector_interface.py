from typing import List, NamedTuple, Optional, Tuple

import numpy as np


# NamedTuple rather than dataclass: the Jetson runs Python 3.6.
class BoundingBox(NamedTuple):
    """Top-left and bottom-right corners, in pixels of the vision frame."""

    x1: float
    y1: float
    x2: float
    y2: float


class Detection(NamedTuple):
    """The object the robot follows, as found in one frame."""

    timestamp: float  # time.monotonic() when the frame was received
    bbox: BoundingBox
    label: str  # text drawn on the video overlay
    confidence: Optional[float] = None  # from 0 to 1

    # Only set by the QR detector
    text: Optional[str] = None  # decoded content, "" if not readable
    corners: Optional[List[Tuple[float, float]]] = None


class Detector:
    """Interface shared by all vision detectors."""

    def detect(self, image: np.ndarray, timestamp: float) -> Optional[Detection]:
        """
        Find the object to follow in one BGR uint8 image of shape
        (height, width, 3). The timestamp of the frame is copied to the
        detection.

        Returns None if nothing was found. A detector that finds several
        candidates must choose one.
        """
        raise NotImplementedError
