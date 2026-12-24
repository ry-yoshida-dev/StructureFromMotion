from enum import Enum


class OutlierStructure(Enum):
    """How the wrong matches of a synthetic scene are made."""

    UNIFORM = "uniform"
    """Between random keypoints, so that no two views agree on them."""
    REPETITIVE = "repetitive"
    """
    Between the keypoints of a point and of its twin, as on a repeated texture,
    so that every pair confuses the same points the same way.
    """
