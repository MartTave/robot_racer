import math
import threading
from typing import Deque, NamedTuple, Optional

from vision.detector_interface import Detection
from vision.vision_worker import VisionResult


class Command(NamedTuple):
    """What the car should do"""
    speed: float  # from 0 (stopped) to 1 (full speed forward)
    steering: float  # from -1 (full left) to 1 (full right)


class CarController:
    """
    Follows the detected object, in a background thread at a fixed rate.

    results[-1] -> state estimation -> errors -> command -> motors

    The car stops if the object has not been seen for too long, whether it is
    lost or the vision has stalled.
    """

    def __init__(
        self,
        results: Deque[VisionResult],
        frame_width: int,
        frame_height: int,
        stop_area: float = 0.2,
        steering_off: bool = False,
        control_period_ms: int = 50,
        kp_steering: float = 1.0,
        kd_steering: float = 0.0,
        kp_speed: float = 0.4,
        throttle_gain: float = 0.2,
        lost_timeout_ms: int = 500,
    ) -> None:
        """
        Args:
            results: latest vision result, written by the vision worker. Only
                read here.
            frame_width: width of the vision frame, in pixels.
            frame_height: height of the vision frame, in pixels.
            stop_area: stop when the bounding box covers this fraction of the
                frame, above 0 and up to 1.
            steering_off: keep the wheels straight, to test the speed control
                alone.
            control_period_ms: time between two iterations of the control loop.
            kp_steering: proportional gain of the steering PD controller.
            kd_steering: derivative gain of the steering PD controller.
            kp_speed: gain of the speed P controller. Higher: brakes later and
                harder.
            throttle_gain: maximum speed, from 0 to 1 (full speed of the car).
            lost_timeout_ms: stop if the object has not been seen for this long.
        """
        self.results = results
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.stop_area = stop_area
        self.steering_off = steering_off
        self.control_period_ms = control_period_ms
        self.kp_steering = kp_steering
        self.kd_steering = kd_steering
        self.kp_speed = kp_speed
        self.throttle_gain = throttle_gain
        self.lost_timeout_ms = lost_timeout_ms

        # Timestamp of the last processed result, to process each only once
        self.last_result_time = float("-inf")
        # Timestamp of the last result that contained a detection
        self.last_seen_time = float("-inf")
        # Estimated state of the object. Raw detection until there is a filter.
        self.estimate: Optional[Detection] = None

        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """Start the control loop."""
        raise NotImplementedError

    def stop(self) -> None:
        """End the control loop and stop the car."""
        raise NotImplementedError

    def _run(self) -> None:
        """
        Control loop: update the estimate, then send a command.
        Must stop the car on exit, even after an exception.
        """
        raise NotImplementedError

    # ---------------------------------------
    # State estimation
    # ---------------------------------------

    def _update_estimate(self, result: VisionResult) -> None:
        """Process a new result, with or without a detection."""
        raise NotImplementedError

    def _is_target_lost(self) -> bool:
        """True if the object has not been seen for too long."""
        raise NotImplementedError

    # ---------------------------------------
    # Control
    # ---------------------------------------

    def _front_error(self, detection: Detection) -> float:
        """
        How far the object is from the stop distance, based on the fraction of
        the frame covered by its bounding box. Close to 1 if very far, 0 when
        it reaches stop_area, negative if too close.
        """
        bbox = detection.bbox
        bbox_area = (bbox.x2 - bbox.x1) * (bbox.y2 - bbox.y1)
        area = bbox_area / (self.frame_width * self.frame_height)

        # The area varies as 1 / distance^2. With the square root, this is
        # 1 - stop_distance / distance.
        return 1 - math.sqrt(area / self.stop_area)

    def _side_error(self, detection: Detection) -> float:
        """
        How far the center of the bounding box is from the center of the
        frame, from -1 (left edge) to 1 (right edge).
        """
        bbox = detection.bbox
        center_x = (bbox.x1 + bbox.x2) / 2
        return 2 * center_x / self.frame_width - 1

    # ---------------------------------------
    # Motors
    # ---------------------------------------

    def _send_command(self, command: Command) -> None:
        """Apply a command to the motors."""
        raise NotImplementedError

    def _stop_car(self) -> None:
        """Stop the motors immediately."""
        raise NotImplementedError
