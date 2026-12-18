import time
from typing import Optional

from control.target_tracker import Command, TargetTracker
from vision.detector_interface import Detection

# From 0 to 1 (full speed of the car)
RUN_SPEED = 0.1


class RunAndStop(TargetTracker):
    """
    Drives straight ahead at a fixed speed, and stops while the object is
    visible.

    The car drives again once the object has not been seen for lost_timeout_ms.
    It also stops while the vision is stalled, since it could not see the object.
    """

    def _control(self, estimate: Optional[Detection]) -> None:
        if estimate is not None or self._is_vision_stalled():
            self._stop_car()
        else:
            self._send_command(Command(speed=RUN_SPEED, steering=0.0))

    def _is_vision_stalled(self) -> bool:
        """True if no frame was processed recently, with or without a detection."""
        return time.monotonic() - self.last_result_time > self.lost_timeout_ms / 1000
