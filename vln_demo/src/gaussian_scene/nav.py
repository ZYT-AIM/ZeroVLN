"""Yaw and quaternion conversion for navigation poses."""

import math
from typing import Tuple

def yaw_to_quat(yaw: float) -> Tuple[float, float, float, float]:
    """``(w, x, y, z)`` for a yaw-only rotation about +y."""
    return (math.cos(yaw / 2.0), 0.0, math.sin(yaw / 2.0), 0.0)


def quat_to_yaw(w: float, x: float, y: float, z: float) -> float:
    """Inverse of :func:`yaw_to_quat`, tolerant of full quaternions.

    Reads the heading off the rotated forward vector, so a quaternion carrying
    some pitch/roll still yields the horizontal heading.
    """
    fx = -2.0 * (x * z + w * y)              # forward = R @ (0, 0, -1)
    fz = -(1.0 - 2.0 * (x * x + y * y))
    return math.atan2(-fx, -fz)
