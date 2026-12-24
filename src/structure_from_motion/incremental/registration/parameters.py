from __future__ import annotations

import math
from dataclasses import dataclass, field

from multi_view_geometry import P3PMethod

from ...consensus import ConsensusParameters


@dataclass(frozen=True)
class RegistrationParameters:
    """
    Settings of the absolute pose of new images.

    The threshold, counts, and ratio default to COLMAP's ``abs_pose_max_error``,
    ``abs_pose_min_num_inliers``, ``abs_pose_min_inlier_ratio``, and
    ``max_reg_trials``.

    Parameters
    ----------
    method : P3PMethod, default P3PMethod.LAMBDA_TWIST
        Minimal solver of the absolute pose.
    max_error_pixels : float, default 12.0
        Largest reprojection error of an inlier of the absolute pose.
    minimum_inlier_count : int, default 30
        Fewest inliers of a registered image; also the fewest visible points of
        a candidate.
    minimum_inlier_ratio : float, default 0.25
        Smallest fraction of the visible points that must be inliers. COLMAP
        passes its ``abs_pose_min_inlier_ratio`` only to RANSAC, to bound the
        iterations; here it also rejects a registration, a check COLMAP does not
        make.
    max_failure_count : int, default 3
        Failed registrations after which an image is no longer tried in a model.
    consensus : ConsensusParameters, optional
        Sample consensus settings.

    Raises
    ------
    ValueError
        If the threshold is not positive and finite, a count is less than its
        minimum, or the ratio is not in [0, 1].
    """

    method: P3PMethod = P3PMethod.LAMBDA_TWIST
    max_error_pixels: float = 12.0
    minimum_inlier_count: int = 30
    minimum_inlier_ratio: float = 0.25
    max_failure_count: int = 3
    consensus: ConsensusParameters = field(default_factory=ConsensusParameters)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (math.isfinite(self.max_error_pixels) and self.max_error_pixels > 0.0):
            raise ValueError(
                f"Invalid max error pixels: must be positive and finite, got {self.max_error_pixels}."
            )
        if self.minimum_inlier_count < 3:
            raise ValueError(
                f"Invalid minimum inlier count: must be at least 3, got {self.minimum_inlier_count}."
            )
        if not 0.0 <= self.minimum_inlier_ratio <= 1.0:
            raise ValueError(
                f"Invalid minimum inlier ratio: must lie in [0, 1], got {self.minimum_inlier_ratio}."
            )
        if self.max_failure_count < 1:
            raise ValueError(
                f"Invalid max failure count: must be positive, got {self.max_failure_count}."
            )
