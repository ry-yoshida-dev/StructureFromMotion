from __future__ import annotations

import math
from dataclasses import dataclass, field

from multi_view_geometry import (
    EpipolarDistance,
    HomographyDecompositionMethod,
    HomographyDistance,
    HomographySolver,
    TriangulationMethod,
)
from sample_consensus import IterativeRefitLocalOptimizer

from ..consensus import ConsensusParameters
from ..parallel import ParallelExecutor
from .planar_ambiguity_resolver import PlanarAmbiguityResolver
from .relative_pose_method import RelativePoseMethod


def _consensus() -> ConsensusParameters:
    return ConsensusParameters(
        local_optimizer=IterativeRefitLocalOptimizer(iterations=3),
        final_optimizer=IterativeRefitLocalOptimizer(iterations=3),
    )


def _homography_consensus() -> ConsensusParameters:
    return ConsensusParameters(
        local_optimizer=IterativeRefitLocalOptimizer(iterations=1),
        final_optimizer=IterativeRefitLocalOptimizer(iterations=1),
    )


@dataclass(frozen=True)
class TwoViewParameters:
    """
    Settings of the geometric verification of image pairs.

    Thresholds are given in pixels and turned into angles by the focal lengths
    of the two cameras. The angular epipolar distance and the Sampson distance of
    a homography are on the same scale, so one threshold serves both models.

    Parameters
    ----------
    method : RelativePoseMethod, default RelativePoseMethod.FIVE_POINT
        Minimal relative pose solver.
    distance : EpipolarDistance, default EpipolarDistance.ANGULAR
        Epipolar distance of the residuals and of the refinement.
    homography_distance : HomographyDistance, default HomographyDistance.SAMPSON
        Homography distance of the residuals and of the refinement.
    decomposition_method : HomographyDecompositionMethod, default FAUGERAS
        Decomposition of the homography of a planar pair into poses.
    max_error_pixels : float, default 4.0
        Largest error of an inlier of either model, COLMAP's ``max_error``.
    minimum_inlier_count : int, default 15
        Fewest inliers of a verified pair, COLMAP's ``min_num_inliers``.
    minimum_inlier_ratio : float, default 0.0
        Smallest fraction of the matches that must be inliers, COLMAP's
        ``min_inlier_ratio`` of ``TwoViewGeometryOptions``, which is disabled
        by default; COLMAP's 0.25 is the a priori inlier ratio that bounds its
        RANSAC iterations, not a check.
    planar_inlier_ratio : float, default 0.8
        Ratio of homography to essential inliers above which the pair is planar or
        panoramic, COLMAP's ``max_H_inlier_ratio``.
    pure_rotation_tolerance : float, default 0.5
        Largest baseline ratio ``|t| / d`` of the homography of a panoramic pair, as
        a multiple of the inlier threshold in radians. Noise of ``s`` radians gives
        the homography of a pure rotation a baseline ratio of the order of ``s``,
        and a baseline ratio is the parallax in radians of points on the plane,
        so the default calls a pair panoramic when its parallax stays below half
        the threshold, two pixels at the default threshold.
    triangulation_method : TriangulationMethod, default OPTIMAL_ANGULAR
        Triangulation of the inliers to measure their angles.
    consensus : ConsensusParameters, optional
        Sample consensus settings of the essential matrix; defaults to three
        iterative re-fits as the local and final optimizers. On synthetic scenes
        they give the inliers of LO+ within 1 % and the pair rotations within
        0.001 degrees, in about half the time.
    homography_consensus : ConsensusParameters, optional
        Sample consensus settings of the homography; defaults to one iterative
        re-fit as the local and final optimizers. The homography decides the
        configuration through its inlier count, and the poses of planar pairs are
        refined by bundle adjustment, so more re-fits change neither the
        configurations nor the reconstructions of the test scenes, while they
        take a quarter of the time of two-view estimation.
    ambiguity_resolver : PlanarAmbiguityResolver, optional
        Choice between the two poses of planar pairs by the rotation loops and the
        plane normals of the other pairs.
    execution : ParallelExecutor, optional
        Where the pairs are verified; serially by default (see
        :class:`ParallelExecutor`). Every backend gives identical results.

    Raises
    ------
    ValueError
        If a threshold or ratio is not positive and finite, a count is less than
        the sample size, or the inlier ratio is not in [0, 1].
    """

    method: RelativePoseMethod = RelativePoseMethod.FIVE_POINT
    distance: EpipolarDistance = EpipolarDistance.ANGULAR
    homography_distance: HomographyDistance = HomographyDistance.SAMPSON
    decomposition_method: HomographyDecompositionMethod = (
        HomographyDecompositionMethod.FAUGERAS
    )
    max_error_pixels: float = 4.0
    minimum_inlier_count: int = 15
    minimum_inlier_ratio: float = 0.0
    planar_inlier_ratio: float = 0.8
    pure_rotation_tolerance: float = 0.5
    triangulation_method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    consensus: ConsensusParameters = field(default_factory=_consensus)
    homography_consensus: ConsensusParameters = field(
        default_factory=_homography_consensus
    )
    ambiguity_resolver: PlanarAmbiguityResolver = field(
        default_factory=PlanarAmbiguityResolver
    )
    execution: ParallelExecutor = field(default_factory=ParallelExecutor)

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("max error pixels", self.max_error_pixels),
            ("planar inlier ratio", self.planar_inlier_ratio),
            ("pure rotation tolerance", self.pure_rotation_tolerance),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        sample_size = max(self.method.sample_size, HomographySolver().sample_size)
        if self.minimum_inlier_count < sample_size:
            raise ValueError(
                f"Invalid minimum inlier count: must be at least {sample_size}, got {self.minimum_inlier_count}."
            )
        if not 0.0 <= self.minimum_inlier_ratio <= 1.0:
            raise ValueError(
                f"Invalid minimum inlier ratio: must lie in [0, 1], got {self.minimum_inlier_ratio}."
            )
