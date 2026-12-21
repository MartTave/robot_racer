from typing import NamedTuple, Optional

from vision.detector_interface import Detection


# In its own module so that it can be imported without the motor drivers.
class Command(NamedTuple):
    """What the car should do"""
    speed: float  # from 0 (stopped) to 1 (full speed forward), negative: brake
    steering: float  # from -1 (full left) to 1 (full right)


class StateEstimate(NamedTuple):
    """Where the controller believes the object is, and what it commands."""

    timestamp: float  # time.monotonic() when the estimate was published
    detection: Optional[Detection]  # None if the object is lost
    # Last command of the controller, None before the first one
    command: Optional[Command] = None
    # False if the command did not reach the motors: --motors-off, or stopped
    # from the gamepad
    applied: bool = False
