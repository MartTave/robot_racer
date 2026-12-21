import math
import threading
import time
import traceback
from typing import Deque, Optional

from jetracer.nvidia_racecar import NvidiaRacecar

from control.kalman_filter import BoxKalmanFilter
from control.state_estimate import Command, StateEstimate
from vision.detector_interface import Detection
from vision.vision_worker import VisionResult

# Below this throttle, the car is considered too slow to need the brake
MIN_DRIVING_SPEED = 0.1


class TargetTracker:
    """
    Follows the detected object, in a background thread at a fixed rate.

    model_detections[-1] -> state estimation -> errors -> command -> motors

    The car stops if the object has not been seen for too long, whether it is
    lost or the vision has stalled.
    """

    def __init__(
        self,
        model_detections: Deque[VisionResult],
        state_estimates: Deque[StateEstimate],
        frame_width: int,
        frame_height: int,
        stop_area: float = 0.1,
        steering_off: bool = False,
        steering_offset: float = 0.0,
        motors_off: bool = False,
        control_period_ms: int = 50,
        kp_steering: float = 1.2,
        kd_steering: float = 0.1,
        kp_speed: float = 0.55,
        kd_speed: float = 0.1,
        throttle_gain: float = 0.14,
        brake_throttle: float = 0.8,
        brake_time_ms: int = 1000,
        lost_timeout_ms: int = 300,
    ) -> None:
        """
        Args:
            model_detections: latest vision result, written by the vision worker. Only
                read here.
            state_estimates: latest state estimate, a deque(maxlen=1) written
                here at each control iteration, for the video overlay.
            frame_width: width of the vision frame, in pixels.
            frame_height: height of the vision frame, in pixels.
            stop_area: stop when the bounding box covers this fraction of the
                frame, above 0 and up to 1.
            steering_off: keep the wheels straight, to test the speed control
                alone.
            steering_offset: added to every steering command before it
                reaches the servo, so that 0 drives straight. Same unit as the
                steering, from -1 to 1. Positive: the wheels turn more to the
                side that 1 turns them to.
            motors_off: compute the commands but do not apply them (neither
                throttle nor steering).
            control_period_ms: time between two iterations of the control loop.
            kp_steering: proportional gain of the steering PD controller.
            kd_steering: derivative gain of the steering PD controller.
            kp_speed: proportional gain of the speed PD controller. Higher:
                brakes later and harder.
            kd_speed: derivative gain of the speed PD controller. Higher: slows
                down more when approaching fast.
            throttle_gain: maximum speed, from 0 to 1 (full speed of the car).
            brake_throttle: strength of the brake, from 0 (no brake) to 1.
            brake_time_ms: how long the brake is applied. Too long: the car
                reverses.
            lost_timeout_ms: stop if the object has not been seen for this long.
        """
        self.model_detections = model_detections
        self.state_estimates = state_estimates
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.stop_area = stop_area
        self.steering_off = steering_off
        self.motors_off = motors_off
        self.control_period_ms = control_period_ms
        self.kp_steering = kp_steering
        self.kd_steering = kd_steering
        self.kp_speed = kp_speed
        self.kd_speed = kd_speed
        self.throttle_gain = throttle_gain
        self.brake_throttle = brake_throttle
        self.brake_time_ms = brake_time_ms
        self.lost_timeout_ms = lost_timeout_ms

        # Timestamp of the last processed result, to process each only once
        self.last_result_time = float("-inf")
        # Timestamp of the last detection accepted by the filter
        self.last_seen_time = float("-inf")
        # Estimates the current position of the object
        self.filter = BoxKalmanFilter(frame_width, frame_height)

        # True once the car has driven since the last brake, see _apply_brake()
        self.brake_ready = False
        # Time when the current brake started, None if not braking
        self.brake_start: Optional[float] = None

        # True while the user holds the car stopped, see toggle_motors()
        self.force_stopped = False

        # Last command, and whether it reached the motors: published with the
        # estimate for the telemetry
        self.command = Command(0.0, 0.0)
        self.command_applied = False

        self.car = NvidiaRacecar()
        self.steering_offset = steering_offset
        self._stop_car()

        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """Start the control loop."""
        self.thread.start()

    def stop(self) -> None:
        """End the control loop and stop the car."""
        self.stop_event.set()
        self.thread.join(timeout=2.0)

    # These two only set a flag, applied by the control loop at its next
    # iteration: the motors must not be accessed from several threads.

    def toggle_motors(self) -> None:
        """Force the car to stop, or let it drive again."""
        self.force_stopped = not self.force_stopped
        if self.force_stopped:
            print("Motors stopped", flush=True)
        elif self.motors_off:
            print("Motors still disabled by --motors-off", flush=True)
        else:
            print("Motors started", flush=True)

    def force_stop(self) -> None:
        """Force the car to stop, until the next toggle_motors()."""
        self.force_stopped = True
        print("Motors stopped", flush=True)

    def _run(self) -> None:
        """
        Control loop: update the filter, predict where the object is now, then
        send a command.
        Must stop the car on exit, even after an exception.
        """
        try:
            while not self.stop_event.wait(self.control_period_ms / 1000):
                model_detection = self.model_detections[-1]
                if model_detection.timestamp > self.last_result_time:
                    self._update_filter(model_detection)

                estimate = self.filter.predict(time.monotonic())
                if self._is_target_lost():
                    estimate = None
                self._control(estimate)
                self._publish_estimate(estimate)
        except Exception:
            traceback.print_exc()
        finally:
            self._stop_car()

    # ---------------------------------------
    # State estimation
    # ---------------------------------------

    def _update_filter(self, model_detection: VisionResult) -> None:
        """Process a new vision result, with or without a detection."""
        self.last_result_time = model_detection.timestamp
        if model_detection.detection is None:
            return  # keep predicting until the target is lost

        dt = model_detection.timestamp - self.last_seen_time
        if dt > self.lost_timeout_ms / 1000:
            # First detection, or the track is too old to be continued
            self.filter.reset()

        if self.filter.update(model_detection.detection, model_detection.timestamp):
            self.last_seen_time = model_detection.timestamp

    def _publish_estimate(self, estimate: Optional[Detection]) -> None:
        """
        Share the estimate used for control, None if the target is lost, and
        the command that followed.
        """
        self.state_estimates.append(
            StateEstimate(time.monotonic(), estimate, self.command, self.command_applied)
        )

    def _is_target_lost(self) -> bool:
        """True if the object has not been seen for too long."""
        return time.monotonic() - self.last_seen_time > self.lost_timeout_ms / 1000

    # ---------------------------------------
    # Control
    # ---------------------------------------

    def _control(self, estimate: Optional[Detection]) -> None:
        """Drive the car, given where the object is, None if it is lost."""
        if estimate is None:
            self._stop_car()
        else:
            self._send_command(self._compute_command(estimate))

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

    def _front_error_rate(self, detection: Detection) -> float:
        """
        Derivative of the front error, per second. Negative when approaching,
        and stronger when the object is close.
        """
        bbox = detection.bbox
        bbox_area = (bbox.x2 - bbox.x1) * (bbox.y2 - bbox.y1)
        # Distances in the unit of the filter, see BoxKalmanFilter
        distance = math.sqrt(self.frame_width * self.frame_height / bbox_area)
        stop_distance = 1 / math.sqrt(self.stop_area)

        # Derivative of 1 - stop_distance / distance
        return stop_distance * self.filter.velocity_distance / distance ** 2

    def _side_error(self, detection: Detection) -> float:
        """
        How far the center of the bounding box is from the center of the
        frame, from -1 (left edge) to 1 (right edge).
        """
        bbox = detection.bbox
        center_x = (bbox.x1 + bbox.x2) / 2
        return 2 * center_x / self.frame_width - 1

    def _side_error_rate(self) -> float:
        """Derivative of the side error, per second."""
        return 2 * self.filter.velocity_x / self.frame_width

    def _compute_command(self, detection: Detection) -> Command:
        """PD controllers for the speed and the steering."""
        speed = (
            self.kp_speed * self._front_error(detection)
            + self.kd_speed * self._front_error_rate(detection)
        )
        speed = self._apply_brake(speed)

        if self.steering_off:
            steering = 0.0
        else:
            steering = (
                self.kp_steering * self._side_error(detection)
                + self.kd_steering * self._side_error_rate()
            )
            steering = max(-1.0, min(steering, 1.0))

        return Command(speed, steering)

    def _apply_brake(self, speed: float) -> float:
        """
        Limit the speed, or brake if it is negative: the car arrives too fast.

        The brake is a reverse pulse of fixed strength and duration, applied
        only once until the car drives again. Otherwise the car would reverse.
        """
        now = time.monotonic()
        if speed < 0 and self.brake_ready:
            self.brake_start = now
            self.brake_ready = False

        if self.brake_start is not None:
            if now - self.brake_start < self.brake_time_ms / 1000:
                return -self.brake_throttle
            self.brake_start = None

        speed = max(0.0, min(speed, self.throttle_gain))
        if speed >= MIN_DRIVING_SPEED:
            self.brake_ready = True
        return speed

    # ---------------------------------------
    # Motors
    # ---------------------------------------

    def _send_command(self, command: Command) -> None:
        """Apply a command to the motors, unless they are disabled."""
        if self.motors_off:
            self._record_command(command, applied=False)
            return
        if self.force_stopped:
            # The car is not driving: it must not brake when it is released
            self.brake_ready = False
            self.brake_start = None
            self._stop_car()
            # Report what the controller wanted, not the stop
            self._record_command(command, applied=False)
            return
        self._set_steering(command.steering)
        self._set_throttle(command.speed)
        self._record_command(command, applied=True)

    def _stop_car(self) -> None:
        """Stop the motors immediately and straighten the wheels."""
        self._set_throttle(0.0)
        self._set_steering(0.0)
        self._record_command(Command(0.0, 0.0), applied=True)

    def _record_command(self, command: Command, applied: bool) -> None:
        """Remember the last command, for the telemetry."""
        self.command = command
        self.command_applied = applied

    def _set_steering(self, steering: float) -> None:
        """
        Turn the wheels, from -1 to 1, corrected by the steering offset.

        Not with car.steering_offset: the car applies it only when the steering
        changes, so never if the steering stays at 0.
        """
        self.car.steering = max(-1.0, min(steering + self.steering_offset, 1.0))

    def _set_throttle(self, throttle: float) -> None:
        """
        Set the motor power, from -1 to 1. Not with car.throttle, whose soft
        start would weaken and delay the brake.
        """
        self.car.throttle_motor.throttle = throttle
