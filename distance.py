"""Distance to a person, and the forward speed that follows from it. No ROS here."""
import numpy as np


def depth_region(xyxy):
    """The middle of the person's box: mostly the person, little background."""
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    return x1 + 0.35 * w, y1 + 0.15 * h, x2 - 0.35 * w, y1 + 0.75 * h


def person_distance(depth, xyxy, image_size):
    """Metres from the camera to the person, or None if depth cannot be trusted.

    depth: 2D array in metres from the ZED. NaN = unknown, -inf = too close, +inf = too far.
    image_size: (width, height) of the image that xyxy belongs to.
    """
    height, width = depth.shape
    sx, sy = width / image_size[0], height / image_size[1]
    left, top, right, bottom = depth_region(xyxy)
    region = depth[max(0, int(top * sy)):int(bottom * sy),
                   max(0, int(left * sx)):int(right * sx)]
    if region.size < 50:
        return None
    if np.mean(np.isneginf(region)) > 0.3:
        return 0.0
    valid = region[np.isfinite(region) & (region > 0)]
    if valid.size < 0.3 * region.size:
        return None
    # Below the median: gaps between arms or legs show the background, which is farther.
    return float(np.percentile(valid, 30))


class DistanceKeeper:
    """Drive forward until follow_distance; start again when the person walks away."""

    def __init__(self, follow_distance, restart_margin, gain, max_speed, min_speed=0.02):
        self.follow_distance = follow_distance
        self.restart_margin = restart_margin    # avoids start-stop-start at the limit
        self.gain = gain
        self.max_speed = max_speed
        self.min_speed = min(min_speed, max_speed)
        self.driving = False

    def speed(self, distance):
        if distance is None:
            return 0.0      # unknown distance means stop; continue once it is known again
        error = distance - self.follow_distance
        if error <= 0.0:
            self.driving = False
        elif error >= self.restart_margin:
            self.driving = True
        if not self.driving:
            return 0.0
        return min(self.max_speed, max(self.min_speed, self.gain * error))
