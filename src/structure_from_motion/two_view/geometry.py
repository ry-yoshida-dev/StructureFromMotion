from __future__ import annotations

from dataclasses import dataclass

from multi_view_geometry import Pose

from .configuration import TwoViewConfiguration


@dataclass(frozen=True, eq=False)
class TwoViewGeometry:
    """
    Verified geometry of an image pair, in the direction first to second.

    Attributes
    ----------
    configuration : TwoViewConfiguration
        What the matches determine.
    pose : Pose or None
        Relative pose mapping the first camera's frame into the second's, with a
        unit translation; None when the pair is degenerate.
    inlier_count : int
        Number of matches consistent with the pose.
    median_triangulation_angle : float
        Median angle in radians between the two rays of the inliers that
        triangulate in front of both cameras; zero without a pose.
    rotation_inlier_ratio : float
        Fraction of the inliers that a rotation alone explains, close to one for a
        pure rotation.
    """

    configuration: TwoViewConfiguration
    pose: Pose | None
    inlier_count: int
    median_triangulation_angle: float
    rotation_inlier_ratio: float
