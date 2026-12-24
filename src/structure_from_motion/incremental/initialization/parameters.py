from __future__ import annotations

import math
from dataclasses import dataclass

from ...two_view import TwoViewGeometry
from .initial_pair_method import InitialPairMethod
from .initial_pair_selector import InitialPairSelector
from .initial_pair_selectors import (
    MostConnectedImageInitialPairSelector,
    WeightedInliersInitialPairSelector,
)


@dataclass(frozen=True)
class InitializationParameters:
    """
    Settings of the start of a model from an image pair.

    The point count, angle, forward motion, and image trial count default to
    COLMAP's ``init_min_num_inliers``, ``init_min_tri_angle``,
    ``init_max_forward_motion``, and ``init_max_reg_trials``.

    Parameters
    ----------
    method : InitialPairMethod, default InitialPairMethod.WEIGHTED_INLIERS
        How candidate pairs are ordered.
    minimum_point_count : int, default 100
        Fewest points that the pair must triangulate after adjustment.
    minimum_triangulation_angle : float, default radians(16)
        Smallest median triangulation angle of those points.
    relaxation_count : int, default 2
        Relaxations while images remain unregistered, COLMAP's
        ``kNumInitRelaxations``: each halves the point count in one pass over the
        images and then the angle in the next, so that the passes take
        ``2 * relaxation_count + 1`` levels (see :meth:`relaxed`).
    max_forward_motion : float, default 0.95
        Largest component of the unit translation of a pair along the viewing
        direction of its first image; pairs moving more straight forward
        triangulate poorly and are skipped. Unlike COLMAP, which never lifts this
        check, the last level of relaxation lifts it, so that a purely
        forward-moving sequence still starts a model.
    max_trial_count : int, default 50
        Most candidates tried for one model, a bound COLMAP does not have: each
        trial triangulates and adjusts the pair.
    max_image_trial_count : int, default 2
        Most trials an image takes part in during one pass over the images.
    max_pose_consistency_error : float, default radians(2)
        Largest ``pose_consistency_error`` of a resolved planar pair, the median
        error of its rotation loops and plane normals against the other pairs
        (see :class:`PlanarAmbiguityResolver`), doubled with each halving of the
        angle, since evidence through intrinsics far off does not agree tightly;
        not in COLMAP.
        It keeps a pair resolved by wrong neighbors from starting a model.

    Raises
    ------
    ValueError
        If a count is out of range or the angle is not positive and finite.
    """

    method: InitialPairMethod = InitialPairMethod.WEIGHTED_INLIERS
    minimum_point_count: int = 100
    minimum_triangulation_angle: float = math.radians(16.0)
    relaxation_count: int = 2
    max_forward_motion: float = 0.95
    max_trial_count: int = 50
    max_image_trial_count: int = 2
    max_pose_consistency_error: float = math.radians(2.0)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_point_count < 1:
            raise ValueError(
                f"Invalid minimum point count: must be positive, got {self.minimum_point_count}."
            )
        if not (
            math.isfinite(self.minimum_triangulation_angle)
            and self.minimum_triangulation_angle > 0.0
        ):
            raise ValueError(
                f"Invalid minimum triangulation angle: must be positive and finite, got {self.minimum_triangulation_angle}."
            )
        if self.relaxation_count < 0:
            raise ValueError(
                f"Invalid relaxation count: must not be negative, got {self.relaxation_count}."
            )
        if not (
            math.isfinite(self.max_pose_consistency_error)
            and self.max_pose_consistency_error > 0.0
        ):
            raise ValueError(
                f"Invalid max pose consistency error: must be positive and finite, got {self.max_pose_consistency_error}."
            )
        if not 0.0 < self.max_forward_motion <= 1.0:
            raise ValueError(
                f"Invalid max forward motion: must lie in (0, 1], got {self.max_forward_motion}."
            )
        for name, count in (
            ("max trial count", self.max_trial_count),
            ("max image trial count", self.max_image_trial_count),
        ):
            if count < 1:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")

    def build_selector(self) -> InitialPairSelector:
        """Return the selector of the configured method."""
        match self.method:
            case InitialPairMethod.WEIGHTED_INLIERS:
                return WeightedInliersInitialPairSelector(
                    angle_scale=self.minimum_triangulation_angle
                )
            case InitialPairMethod.MOST_CONNECTED_IMAGE:
                return MostConnectedImageInitialPairSelector()

    @property
    def level_count(self) -> int:
        """Number of levels of relaxation, the first being none: ``2 * relaxation_count + 1``."""
        return 2 * self.relaxation_count + 1

    def relaxed(self, level: int) -> tuple[int, float]:
        """
        Return the minimum point count and angle at the level ``level`` of relaxation.

        As in COLMAP's ``IncrementalPipeline::Run``, odd levels halve the point
        count of the level before and even levels the angle: the point count is
        halved ``ceil(level / 2)`` times and the angle ``floor(level / 2)`` times.
        """
        return (
            max(1, self.minimum_point_count >> ((level + 1) // 2)),
            self.minimum_triangulation_angle / (1 << (level // 2)),
        )

    def is_planar_pose_trusted(self, geometry: TwoViewGeometry, level: int) -> bool:
        """
        Return whether the pose of a pair may start a model after ``level`` relaxations.

        A pair with a single candidate always may; an ambiguous pair only when it
        is resolved and its pose consistency error is within the bound, doubled
        with each halving of the angle.
        """
        if not geometry.is_ambiguous:
            return True
        return (
            geometry.is_pose_resolved
            and geometry.pose_consistency_error
            <= self.max_pose_consistency_error * (1 << (level // 2))
        )

    def is_forward_motion_limited(self, level: int) -> bool:
        """Return whether the forward motion is limited at the level ``level`` of relaxation."""
        return level == 0 or level < self.level_count - 1
