from __future__ import annotations

import math
from dataclasses import dataclass, field

from bundle_adjustment import BundleAdjuster, SoftL1Loss

from .intrinsic_refinement_parameters import IntrinsicRefinementParameters


def _local_adjuster() -> BundleAdjuster:
    return BundleAdjuster(loss=SoftL1Loss(scale=1.0), max_iterations=25)


def _global_adjuster() -> BundleAdjuster:
    return BundleAdjuster(max_iterations=50)


@dataclass(frozen=True)
class AdjustmentParameters:
    """
    Local and global bundle adjustment and their schedule, with COLMAP's defaults.

    Parameters
    ----------
    local_adjuster : BundleAdjuster, optional
        Adjuster of local bundle adjustment; defaults to a soft L1 loss of one
        standard deviation and 25 iterations.
    is_local_loss_robust_once : bool, default True
        Whether only the first local round uses the loss of the local adjuster,
        later rounds least squares, as COLMAP does: once filtering has removed
        the outliers, least squares converges faster.
    global_adjuster : BundleAdjuster, optional
        Adjuster of global bundle adjustment; defaults to least squares and 50
        iterations. Choose ``LinearSolver.ITERATIVE_SCHUR`` for thousands of
        images.
    local_image_count : int, default 6
        Registered images adjusted with a new image: those sharing the most
        points with it.
    local_refinement_count : int, default 2
        Most rounds of local adjustment and filtering after a registration.
    global_refinement_count : int, default 5
        Most rounds of global adjustment and filtering.
    local_refinement_change_ratio : float, default 0.001
        Fraction of the adjusted observations that a local round must change
        for another round.
    global_refinement_change_ratio : float, default 0.0005
        Fraction of the used observations that a global round must change for
        another round.
    global_image_ratio : float, default 1.1
        Growth of the registered images since the last global adjustment that
        triggers the next one.
    global_point_ratio : float, default 1.1
        Growth of the points that triggers the next global adjustment.
    global_image_frequency : int, default 500
        Registered images since the last global adjustment that trigger the next.
    global_point_frequency : int, default 250000
        New points since the last global adjustment that trigger the next.
    small_model_image_count : int, default 10
        Fewest registered images from which global adjustment uses the global
        adjuster as it is; smaller models get tighter tolerances and more
        iterations (see :meth:`ModelAdjuster.global_adjuster`), COLMAP's
        ``kMinNumRegFramesForFastBA``. 0 disables the tightening.
    intrinsic_refinement : IntrinsicRefinementParameters, optional
        Which intrinsics are refined.

    Raises
    ------
    ValueError
        If a count is negative, a ratio is not finite, or a growth ratio is not
        greater than 1.
    """

    local_adjuster: BundleAdjuster = field(default_factory=_local_adjuster)
    is_local_loss_robust_once: bool = True
    global_adjuster: BundleAdjuster = field(default_factory=_global_adjuster)
    local_image_count: int = 6
    local_refinement_count: int = 2
    global_refinement_count: int = 5
    local_refinement_change_ratio: float = 0.001
    global_refinement_change_ratio: float = 0.0005
    global_image_ratio: float = 1.1
    global_point_ratio: float = 1.1
    global_image_frequency: int = 500
    global_point_frequency: int = 250_000
    small_model_image_count: int = 10
    intrinsic_refinement: IntrinsicRefinementParameters = field(
        default_factory=IntrinsicRefinementParameters
    )

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, count in (
            ("local image count", self.local_image_count),
            ("local refinement count", self.local_refinement_count),
            ("global refinement count", self.global_refinement_count),
            ("small model image count", self.small_model_image_count),
        ):
            if count < 0:
                raise ValueError(f"Invalid {name}: must not be negative, got {count}.")
        for name, count in (
            ("global image frequency", self.global_image_frequency),
            ("global point frequency", self.global_point_frequency),
        ):
            if count < 1:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")
        for name, ratio in (
            ("local refinement change ratio", self.local_refinement_change_ratio),
            ("global refinement change ratio", self.global_refinement_change_ratio),
        ):
            if not (math.isfinite(ratio) and ratio >= 0.0):
                raise ValueError(
                    f"Invalid {name}: must be non-negative and finite, got {ratio}."
                )
        for name, ratio in (
            ("global image ratio", self.global_image_ratio),
            ("global point ratio", self.global_point_ratio),
        ):
            if not (math.isfinite(ratio) and ratio > 1.0):
                raise ValueError(
                    f"Invalid {name}: must be finite and greater than 1, got {ratio}."
                )
