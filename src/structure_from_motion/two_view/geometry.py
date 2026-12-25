from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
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
    candidate_normals : Float64Array
        Unit normal of the plane in the first camera's frame, pointing away from
        it, for each candidate pose of a planar pair, with shape (C, 3); shape
        (0, 3) for any other pair. The two candidates of a plane disagree on its
        normal, which other pairs seeing the same plane tell apart.
    selected_pose_index : int
        The candidate taken as the pose of the pair.
    is_pose_resolved : bool
        Whether the selected pose is known to be the right candidate: always for
        a single candidate, and for an ambiguous pair once the other pairs of the
        view graph tell its candidates apart (see :class:`PlanarAmbiguityResolver`).
    inlier_count : int
        Number of matches consistent with the pose.
    homography_inlier_ratio : float
        Inliers of the homography over inliers of the essential matrix, the
        evidence of a plane or a pure rotation; infinite when only the homography
        fits.
    baseline_ratio : float
        Length of the translation over the distance of the plane, ``|t| / d``, of
        the homography; zero for a pure rotation.
    pose_consistency_error : float, default inf
        Median error in radians of the selected pose of an ambiguous pair against
        the selected poses of the other pairs, as :class:`PlanarAmbiguityResolver`
        measures it; infinite until measured or when no other pair gives
        evidence. It bounds how well a resolved pair agrees with the graph.
    match_count : int, default 0
        Number of distinct putative matches the pair was verified from; zero
        when not recorded.

    Raises
    ------
    ValueError
        If the angles do not match the poses, the normals are neither one per pose
        nor absent, the selected index is out of range, or a single candidate is not
        resolved.
    """

    configuration: TwoViewConfiguration
    candidate_poses: Sequence[Pose]
    candidate_triangulation_angles: Sequence[float]
    candidate_normals: Float64Array
    selected_pose_index: int
    is_pose_resolved: bool
    inlier_count: int
    homography_inlier_ratio: float
    baseline_ratio: float
    pose_consistency_error: float = math.inf
    match_count: int = 0

    def __post_init__(self) -> None:
        """Validate the candidates and store them as tuples and a read-only array."""
        poses = tuple(self.candidate_poses)
        angles = tuple(float(angle) for angle in self.candidate_triangulation_angles)
        if len(angles) != len(poses):
            raise ValueError(
                f"Invalid candidate triangulation angles: must be one per pose, got {len(angles)} for {len(poses)}."
            )
        normals = np.array(self.candidate_normals, dtype=np.float64, copy=True)
        if (
            normals.ndim != 2
            or normals.shape[1:] != (3,)
            or len(normals)
            not in (
                0,
                len(poses),
            )
        ):
            raise ValueError(
                f"Invalid candidate normals: must have shape (0, 3) or ({len(poses)}, 3), got shape {normals.shape}."
            )
        normals.setflags(write=False)
        object.__setattr__(self, "candidate_normals", normals)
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
        return cls(
            TwoViewConfiguration.DEGENERATE,
            (),
            (),
            np.empty((0, 3)),
            0,
            True,
            0,
            0.0,
            0.0,
        )

    @property
    def inlier_ratio(self) -> float:
        """Inliers over putative matches, or 1 when the matches were not recorded."""
        if self.match_count == 0:
            return 1.0
        return self.inlier_count / self.match_count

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
    def is_planar(self) -> bool:
        """Whether every candidate pose comes with the normal of its plane."""
        return len(self.candidate_normals) > 0

    @property
    def is_ambiguous(self) -> bool:
        """Whether more than one pose explains the inliers equally well."""
        return len(self.candidate_poses) > 1
