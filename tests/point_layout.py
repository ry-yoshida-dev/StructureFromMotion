from enum import Enum


class PointLayout(Enum):
    """How the points of a synthetic scene are placed."""

    VOLUME = "volume"
    """Filling a box."""
    PLANE = "plane"
    """On one plane, which makes every pair of views related by a homography."""
