from __future__ import annotations

from collections.abc import Sequence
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
    candidate_poses : Sequence[Pose]
        Relative poses mapping the first camera's frame into the second's that
        explain the inliers equally well, with a unit translation, or zero for a
        pure rotation: one for a calibrated or panoramic pair, up to two for a
        planar pair, none for a degenerate one.
    candidate_triangulation_angles : Sequence[float]
        Median angle in radians between the two rays of the inliers that
        triangulate in front of both cameras, for each candidate pose; zero for a
        pure rotation.
    selected_pose_index : int
        The candidate taken as the pose of the pair.
    is_pose_resolved : bool
        Whether the selected pose is known to be the right candidate: always for
        a single candidate, and for an ambiguous pair once the loops of the view
        graph tell its candidates apart.
    inlier_count : int
        Number of matches consistent with the pose.
    homography_inlier_ratio : float
        Inliers of the homography over inliers of the essential matrix, the
        evidence of a plane or a pure rotation; infinite when only the homography
        fits.
    baseline_ratio : float
        Length of the translation over the distance of the plane, ``|t| / d``, of
        the homography; zero for a pure rotation.

    Raises
    ------
    ValueError
        If the angles do not match the poses, the selected index is out of range,
        or a single candidate is not resolved.
    """

    configuration: TwoViewConfiguration
    candidate_poses: Sequence[Pose]
    candidate_triangulation_angles: Sequence[float]
    selected_pose_index: int
    is_pose_resolved: bool
    inlier_count: int
    homography_inlier_ratio: float
    baseline_ratio: float

    def __post_init__(self) -> None:
        """Validate the candidates and store them as tuples."""
        poses = tuple(self.candidate_poses)
        angles = tuple(float(angle) for angle in self.candidate_triangulation_angles)
        if len(angles) != len(poses):
            raise ValueError(
                f"Invalid candidate triangulation angles: must be one per pose, got {len(angles)} for {len(poses)}."
            )
        if poses and not 0 <= self.selected_pose_index < len(poses):
            raise ValueError(
                f"Invalid selected pose index: must lie in [0, {len(poses)}), got {self.selected_pose_index}."
            )
        if len(poses) <= 1 and not self.is_pose_resolved:
            raise ValueError(
                "Invalid pose resolution: a geometry with at most one candidate is resolved."
            )
        object.__setattr__(self, "candidate_poses", poses)
        object.__setattr__(self, "candidate_triangulation_angles", angles)

    @classmethod
    def degenerate(cls) -> TwoViewGeometry:
        """Return the geometry of a pair that no model fits."""
        return cls(TwoViewConfiguration.DEGENERATE, (), (), 0, True, 0, 0.0, 0.0)

    @property
    def pose(self) -> Pose | None:
        """The selected relative pose, or None for a degenerate pair."""
        if not self.candidate_poses:
            return None
        return self.candidate_poses[self.selected_pose_index]

    @property
    def median_triangulation_angle(self) -> float:
        """The median triangulation angle of the selected pose; zero without one."""
        if not self.candidate_triangulation_angles:
            return 0.0
        return self.candidate_triangulation_angles[self.selected_pose_index]

    @property
    def is_ambiguous(self) -> bool:
        """Whether more than one pose explains the inliers equally well."""
        return len(self.candidate_poses) > 1
