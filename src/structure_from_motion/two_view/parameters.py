from __future__ import annotations

import math
from dataclasses import dataclass, field

from multi_view_geometry import EpipolarDistance, TriangulationMethod
from sample_consensus import IterativeRefitLocalOptimizer

from ..consensus import ConsensusParameters
from .relative_pose_method import RelativePoseMethod


def _consensus() -> ConsensusParameters:
    return ConsensusParameters(
        local_optimizer=IterativeRefitLocalOptimizer(iterations=3),
        final_optimizer=IterativeRefitLocalOptimizer(iterations=3),
    )


@dataclass(frozen=True)
class TwoViewParameters:
    """
    Settings of the geometric verification of image pairs.

    Thresholds are given in pixels and turned into angles by the focal lengths
    of the two cameras.

    Parameters
    ----------
    method : RelativePoseMethod, default RelativePoseMethod.FIVE_POINT
        Minimal relative pose solver.
    distance : EpipolarDistance, default EpipolarDistance.ANGULAR
        Epipolar distance of the residuals and of the refinement.
    max_error_pixels : float, default 4.0
        Largest epipolar error of an inlier, as in COLMAP.
    minimum_inlier_count : int, default 15
        Fewest inliers of a verified pair, as in COLMAP.
    minimum_inlier_ratio : float, default 0.25
        Smallest fraction of the matches that must be inliers, as in COLMAP.
    panoramic_inlier_ratio : float, default 0.8
        Fraction of the inliers explained by a rotation alone from which a pair is
        panoramic, COLMAP's ratio of homography to essential inliers.
    minimum_triangulation_angle : float, default radians(1.0)
        Median triangulation angle below which a pair is panoramic.
    triangulation_method : TriangulationMethod, default OPTIMAL_ANGULAR
        Triangulation of the inliers to measure their angles.
    consensus : ConsensusParameters, optional
        Sample consensus settings; defaults to three iterative re-fits as the
        local and final optimizers, which find the same inliers as LO+ on
        synthetic scenes with up to 60 % wrong matches in less than half the
        time.

    Raises
    ------
    ValueError
        If a threshold is not positive and finite, a count is less than the sample
        size, or a ratio is not in [0, 1].
    """

    method: RelativePoseMethod = RelativePoseMethod.FIVE_POINT
    distance: EpipolarDistance = EpipolarDistance.ANGULAR
    max_error_pixels: float = 4.0
    minimum_inlier_count: int = 15
    minimum_inlier_ratio: float = 0.25
    panoramic_inlier_ratio: float = 0.8
    minimum_triangulation_angle: float = math.radians(1.0)
    triangulation_method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    consensus: ConsensusParameters = field(default_factory=_consensus)

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("max error pixels", self.max_error_pixels),
            ("minimum triangulation angle", self.minimum_triangulation_angle),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        if self.minimum_inlier_count < self.method.sample_size:
            raise ValueError(
                f"Invalid minimum inlier count: must be at least {self.method.sample_size}, got {self.minimum_inlier_count}."
            )
        for name, value in (
            ("minimum inlier ratio", self.minimum_inlier_ratio),
            ("panoramic inlier ratio", self.panoramic_inlier_ratio),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"Invalid {name}: must lie in [0, 1], got {value}.")
