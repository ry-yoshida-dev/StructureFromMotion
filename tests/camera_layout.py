from enum import Enum


class CameraLayout(Enum):
    """How the cameras of a synthetic scene are placed."""

    ORBIT = "orbit"
    """On a ring around the points, looking at their center."""
    FORWARD_MOTION = "forward_motion"
    """Along a line, looking ahead in the direction of travel."""
