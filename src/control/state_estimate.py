from typing import NamedTuple, Optional

from vision.detector_interface import Detection


# In its own module so that it can be imported without the motor drivers.
class StateEstimate(NamedTuple):
    """Where the car controller believes the object is."""

    timestamp: float  # time.monotonic() when the estimate was published
    detection: Optional[Detection]  # None if the object is lost
