import math
from typing import Optional

import numpy as np

from vision.detector_interface import BoundingBox, Detection

# A detection is rejected if its squared distance to the prediction, in standard
# deviations, is above this. 99.9 % of the correct ones are below (chi-squared
# law with 3 degrees of freedom: center x, center y, distance).
OUTLIER_THRESHOLD = 16.3


class ConstantVelocityFilter:
    """
    Kalman filter for one value that moves at a nearly constant velocity.

    x = [value, velocity], P = covariance of x.
    """

    def __init__(
        self,
        value: float,
        noise_std: float,
        initial_velocity_std: float,
        acceleration_std: float,
    ) -> None:
        """
        Args:
            value: first measurement.
            noise_std: noise of this first measurement.
            initial_velocity_std: how fast the value may be moving at first.
            acceleration_std: how much the velocity may change, per second.
                Higher: reacts faster but smooths less.
        """
        self.x = np.array([value, 0.0])
        self.P = np.diag([noise_std ** 2, initial_velocity_std ** 2])
        self.acceleration_std = acceleration_std

    def advance(self, dt: float) -> None:
        """Move the state forward by dt seconds. The uncertainty grows."""
        F = np.array([[1.0, dt], [0.0, 1.0]])
        # Effect of an unknown acceleration, constant during dt
        G = np.array([dt ** 2 / 2, dt]) * self.acceleration_std
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.outer(G, G)

    def squared_distance(self, value: float, noise_std: float) -> float:
        """Squared distance of a measurement to the state, in std deviations."""
        return (value - self.x[0]) ** 2 / (self.P[0, 0] + noise_std ** 2)

    def correct(self, value: float, noise_std: float) -> None:
        """Correct the state with a measurement made at the same time."""
        K = self.P[:, 0] / (self.P[0, 0] + noise_std ** 2)  # Kalman gain
        self.x = self.x + K * (value - self.x[0])
        self.P = self.P - np.outer(K, self.P[0, :])

    def predict(self, dt: float) -> float:
        """Value in dt seconds. Does not change the state."""
        return self.x[0] + self.x[1] * dt


class BoxKalmanFilter:
    """
    Tracks the bounding box of the object with three independent filters:
    center x, center y and distance.

    The distance is sqrt(frame area / box area): it is proportional to the real
    distance, so it varies linearly when the object moves at constant speed,
    unlike the area. It is 1 when the box fills the frame.

    The state stays at the time of the last processed frame. predict()
    extrapolates from there, which compensates for the delay of the vision.

    Lengths in the settings are fractions of the frame width for the center.
    The noise of the box size is a fraction of the box size itself: the larger
    the box, the more its size jitters.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        center_noise: float = 0.005,
        size_noise: float = 0.25,
        center_initial_velocity: float = 1.0,
        distance_initial_velocity: float = 5.0,
        center_acceleration: float = 2.0,
        distance_acceleration: float = 15.0,
    ) -> None:
        """
        All settings are standard deviations.

        Args:
            frame_width: width of the vision frame, in pixels.
            frame_height: height of the vision frame, in pixels.
            center_noise: noise of the detected center. Higher: smoother.
            size_noise: noise of the detected box size, as a fraction of this
                size. Higher: smoother.
            center_initial_velocity: velocity of a new object, per second.
            distance_initial_velocity: same for the distance.
            center_acceleration: how much the velocity of the center changes,
                per second. Higher: reacts faster but smooths less.
            distance_acceleration: same for the distance.
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_size = math.sqrt(frame_width * frame_height)
        # Center settings converted to pixels
        self.center_noise = center_noise * frame_width
        self.center_initial_velocity = center_initial_velocity * frame_width
        self.center_acceleration = center_acceleration * frame_width
        self.size_noise = size_noise
        self.distance_initial_velocity = distance_initial_velocity
        self.distance_acceleration = distance_acceleration

        self.reset()

    def reset(self) -> None:
        """Forget the object. The next detection starts a new track."""
        # Last accepted detection, None if there is no track
        self.detection: Optional[Detection] = None
        self.timestamp = float("-inf")
        self.last_was_rejected = False

    @property
    def velocity_x(self) -> float:
        """Horizontal velocity of the center, in pixels per second."""
        return float(self.center_x.x[1])

    @property
    def velocity_distance(self) -> float:
        """Velocity of the distance, per second. Negative when approaching."""
        return float(self.distance.x[1])

    def update(self, detection: Detection, timestamp: float) -> bool:
        """
        Use a new detection, made on the frame received at timestamp.

        Returns False if it was rejected, because it is too far from the
        prediction or because its box is empty. Two detections in a row too far
        from the prediction mean that the prediction is wrong, for example
        after a sudden stop: the second one starts a new track.
        """
        x1, y1, x2, y2 = detection.bbox
        if x2 <= x1 or y2 <= y1:
            return False

        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        distance = self.frame_size / math.sqrt((x2 - x1) * (y2 - y1))
        # A relative error on the size is the same relative error on the distance
        distance_noise = self.size_noise * distance

        if self.detection is not None:
            measurements = [
                (self.center_x, center_x, self.center_noise),
                (self.center_y, center_y, self.center_noise),
                (self.distance, distance, distance_noise),
            ]
            # Even if the detection is then rejected, the state is still valid,
            # just more uncertain
            for axis, _, _ in measurements:
                axis.advance(timestamp - self.timestamp)
            self.timestamp = timestamp

            squared_distance = sum(
                axis.squared_distance(value, noise)
                for axis, value, noise in measurements
            )
            if squared_distance <= OUTLIER_THRESHOLD:
                for axis, value, noise in measurements:
                    axis.correct(value, noise)
            elif not self.last_was_rejected:
                self.last_was_rejected = True
                return False
            else:
                self.reset()

        if self.detection is None:
            self.center_x = ConstantVelocityFilter(
                center_x, self.center_noise,
                self.center_initial_velocity, self.center_acceleration,
            )
            self.center_y = ConstantVelocityFilter(
                center_y, self.center_noise,
                self.center_initial_velocity, self.center_acceleration,
            )
            self.distance = ConstantVelocityFilter(
                distance, distance_noise,
                self.distance_initial_velocity, self.distance_acceleration,
            )

        self.detection = detection
        self.timestamp = timestamp
        self.last_was_rejected = False
        return True

    def predict(self, timestamp: float) -> Optional[Detection]:
        """
        Estimated detection at timestamp, None if there is no track. Does not
        change the state. The aspect ratio, label and confidence are those of
        the last accepted detection.
        """
        if self.detection is None:
            return None

        dt = timestamp - self.timestamp
        # The extrapolation must not leave the frame, nor be larger than it
        center_x = min(max(self.center_x.predict(dt), 0.0), self.frame_width)
        center_y = min(max(self.center_y.predict(dt), 0.0), self.frame_height)
        distance = max(self.distance.predict(dt), 1.0)

        x1, y1, x2, y2 = self.detection.bbox
        aspect_ratio = math.sqrt((x2 - x1) / (y2 - y1))
        half_width = self.frame_size / distance * aspect_ratio / 2
        half_height = self.frame_size / distance / aspect_ratio / 2

        return self.detection._replace(
            bbox=BoundingBox(
                float(center_x - half_width),
                float(center_y - half_height),
                float(center_x + half_width),
                float(center_y + half_height),
            )
        )
