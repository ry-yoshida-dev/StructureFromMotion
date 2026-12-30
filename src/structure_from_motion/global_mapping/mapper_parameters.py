from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import override

from bundle_adjustment import BundleAdjuster, HuberLoss
from multi_view_geometry import (
    GlobalPositioningParameters,
    RandomPositionInitializer,
    RotationAveragingParameters,
)

from ..mapper import Mapper
from ..mapper_parameters import MapperParameters
from ..reconstruction.adjustment import AdjustmentParameters, ModelAdjuster
from ..reconstruction.filtering import FilterParameters, ImageFilter
from ..reconstruction.triangulation import TrackTriangulator, TriangulationParameters
from .agreeing_pair_selector import AgreeingPairSelector
from .consistent_match_filter import ConsistentMatchFilter
from .global_refiner import GlobalRefiner
from .global_retriangulator import GlobalRetriangulator
from .mapper import GlobalMapper
from .rotation_estimator import GlobalRotationEstimator
from .scale_consistent_component_splitter import ScaleConsistentComponentSplitter
from .track_positioner import TrackPositioner
from .view_graph_calibrator import ViewGraphCalibrator


def _adjustment() -> AdjustmentParameters:
    return AdjustmentParameters(
        global_adjuster=BundleAdjuster(loss=HuberLoss(scale=1.0), max_iterations=200)
    )


def _triangulation() -> TriangulationParameters:
    return TriangulationParameters(
        creation_max_error_pixels=15.0,
        continuation_max_error_pixels=15.0,
        retriangulation_max_error_pixels=15.0,
        minimum_triangulation_angle=math.radians(1.0),
    )


def _filtering() -> FilterParameters:
    return FilterParameters(minimum_triangulation_angle=math.radians(1.0))


@dataclass(frozen=True)
class GlobalMapperParameters(MapperParameters):
    """
    Settings of global mapping, stage by stage, with GLOMAP's defaults.

    The defaults follow GLOMAP's ``GlobalMapperOptions`` and the options it
    holds (``glomap/controllers/global_mapper.h`` and ``glomap/types.h``).

    Parameters
    ----------
    view_graph_calibration : ViewGraphCalibrator or None, optional
        Calibration of the focal lengths that are not known from the verified
        pairs before rotation averaging, GLOMAP's step 1, and the relative
        poses estimated anew with them; None skips it, GLOMAP's
        ``skip_view_graph_calibration``, which is off by default.
    rotation_averaging : RotationAveragingParameters, optional
        Settings of rotation averaging, GLOMAP's ``RotationEstimatorOptions``
        (see :class:`RotationAveragingParameters` for the deviations).
    max_rotation_error : float, default radians(10)
        Largest angle of a kept pair against the averaged rotations, GLOMAP's
        ``InlierThresholdOptions::max_rotation_error``.
    rotation_round_count : int, default 2
        Rounds of rotation averaging and filtering; GLOMAP runs two.
    is_rotation_weighted : bool, default False
        Whether each pair is weighted by its inlier count in rotation averaging,
        GLOMAP's ``use_weight``.
    minimum_inlier_count : int, default 30
        Fewest inlier matches of a pair used for rotations, GLOMAP's
        ``min_inlier_num``.
    minimum_inlier_ratio : float, default 0.25
        Smallest fraction of its putative matches that the inliers of a pair
        used for rotations and tracks make up, GLOMAP's ``min_inlier_ratio``.
        The incremental mapper keeps COLMAP's behaviour, which applies no
        ratio by default (``TwoViewParameters.minimum_inlier_ratio``).
    positioning : GlobalPositioningParameters, optional
        Settings of global positioning; the defaults position cameras and points
        jointly with a Huber loss of 0.1, as GLOMAP does, but from the linear
        start rather than GLOMAP's random one (see
        :class:`GlobalPositioningParameters`); a random start draws from the
        pipeline's seed.
    max_angle_error : float, default radians(1)
        Largest angle between an observation's ray and its positioned point,
        GLOMAP's ``max_angle_error``.
    uncalibrated_angle_factor : float, default 2.0
        Multiple of that angle for the cameras whose focal length is not known;
        GLOMAP's ``FilterTracksByAngle`` doubles it.
    max_track_length : int, default 25
        Most observations of a point in the positioning beyond the floor of
        each image, a hashed subset of longer tracks; GLOMAP's
        ``max_num_view_per_track`` of 100 drops longer tracks instead. Measured
        on 100 images that all see 2500 points, 25 position 20 times faster than
        100 with the same final errors (see :class:`TrackPositioner`).
    minimum_image_observation_count : int, default 50
        Fewest observations of an image kept in the positioning, or all of
        them; GLOMAP has no such floor, as it keeps whole tracks.
    max_depth_ratio : float, default 100.0
        Largest ratio between an observation's depth and the median depth of
        its image for the observation to link its image to others when the
        rigid components of the positioning are split (see
        :class:`ScaleConsistentComponentSplitter`); infinity links by every agreeing
        observation. GLOMAP has no such split.
    minimum_shared_point_count : int, default 5
        Fewest points with consistent observations that link two images in that
        split, the fewest that GLOMAP's optional pruning counts for a pair.
    adjustment : AdjustmentParameters, optional
        Bundle adjustment; the global adjuster defaults to GLOMAP's Huber loss
        of one standard deviation (``thres_loss_function``) and 200 iterations
        (``max_num_iterations``), with the intrinsic refinement of the
        incremental mapper. The local adjustment, its rounds, those of
        ``global_refinement_count``, and the growth schedule belong to the
        incremental mapper and are not used.
    triangulation : TriangulationParameters, optional
        Completion and re-triangulation of tracks; the reprojection thresholds
        default to GLOMAP's ``tri_complete_max_reproj_error`` and
        ``tri_merge_max_reproj_error`` of 15 pixels and the minimum angle to
        its ``tri_min_angle`` of 1 degree (``TriangulatorOptions``), and the
        adjustment and filter that follow apply the tighter threshold of
        ``filtering``. The ``retriangulation_*`` settings belong to the
        incremental mapper's re-triangulation of pairs and are not used.
    filtering : FilterParameters, optional
        Checks of observations, points, and images; the minimum triangulation
        angle defaults to GLOMAP's ``min_triangulation_angle`` of 1 degree and
        the reprojection threshold to the incremental mapper's 4 pixels. The
        models are filtered once finished, so ``image_filter_start_count`` is
        not used.
    adjustment_round_count : int, default 3
        Rounds of adjustment and filtering, GLOMAP's
        ``num_iteration_bundle_adjustment``.
    retriangulation_count : int, default 1
        Rounds of re-triangulation from every verified pair, GLOMAP's
        ``num_iteration_retriangulation``.
    retriangulation_minimum_match_count : int, default 15
        Fewest matches of a verified pair for it to join the re-triangulated
        tracks, GLOMAP's ``TriangulatorOptions::min_num_matches``.
    retriangulation_refinement_count : int, default 5
        Most rounds of point adjustment, completion, and filtering in each
        re-triangulation, COLMAP's ``ba_global_max_refinements``.
    retriangulation_change_ratio : float, default 0.0005
        Fraction of the observations those rounds may change for them to
        stop, COLMAP's ``ba_global_max_refinement_change``.
    initial_error_scale : float, default 10.0
        Multiple of the reprojection threshold of the filter right after
        positioning; GLOMAP uses 10.
    stable_change_ratio : float, default 0.001
        Fraction of the tracks the filters may change for the adjustment
        rounds to stop, GLOMAP's 0.1 percent.
    minimum_model_size : int, default 10
        Fewest images of a kept model other than the first, as for the
        incremental mapper.
    max_model_count : int, default 50
        Most models returned.

    Raises
    ------
    ValueError
        If an angle is not positive and finite, or a count or ratio is out of
        range.
    """

    view_graph_calibration: ViewGraphCalibrator | None = field(
        default_factory=ViewGraphCalibrator
    )
    rotation_averaging: RotationAveragingParameters = field(
        default_factory=RotationAveragingParameters
    )
    max_rotation_error: float = math.radians(10.0)
    rotation_round_count: int = 2
    is_rotation_weighted: bool = False
    minimum_inlier_count: int = 30
    minimum_inlier_ratio: float = 0.25
    positioning: GlobalPositioningParameters = field(
        default_factory=GlobalPositioningParameters
    )
    max_angle_error: float = math.radians(1.0)
    uncalibrated_angle_factor: float = 2.0
    max_track_length: int = 25
    minimum_image_observation_count: int = 50
    max_depth_ratio: float = 100.0
    minimum_shared_point_count: int = 5
    adjustment: AdjustmentParameters = field(default_factory=_adjustment)
    triangulation: TriangulationParameters = field(default_factory=_triangulation)
    filtering: FilterParameters = field(default_factory=_filtering)
    adjustment_round_count: int = 3
    retriangulation_count: int = 1
    retriangulation_minimum_match_count: int = 15
    retriangulation_refinement_count: int = 5
    retriangulation_change_ratio: float = 0.0005
    initial_error_scale: float = 10.0
    stable_change_ratio: float = 0.001
    minimum_model_size: int = 10
    max_model_count: int = 50

    def __post_init__(self) -> None:
        """Validate the settings by building the mapper once."""
        _ = self.build_mapper()

    @override
    def build_mapper(self, seed: int = 0) -> Mapper:
        """
        Return a global mapper with these settings.

        The only random choice of global mapping is the random start of
        global positioning, GLOMAP's: when ``positioning`` uses a
        :class:`RandomPositionInitializer`, it draws from ``seed`` in place of
        its own. The default linear start draws nothing.
        """
        positioning = self.positioning
        match positioning.initializer:
            case RandomPositionInitializer() as initializer:
                positioning = dataclasses.replace(
                    positioning,
                    initializer=dataclasses.replace(initializer, seed=seed),
                )
            case _:
                pass
        return GlobalMapper(
            view_graph_calibrator=self.view_graph_calibration,
            rotation_estimator=GlobalRotationEstimator(
                averaging=self.rotation_averaging,
                max_rotation_error=self.max_rotation_error,
                round_count=self.rotation_round_count,
                is_weighted=self.is_rotation_weighted,
            ),
            pair_selector=AgreeingPairSelector(
                max_rotation_error=self.max_rotation_error,
                minimum_inlier_count=self.minimum_inlier_count,
                minimum_inlier_ratio=self.minimum_inlier_ratio,
            ),
            track_positioner=TrackPositioner(
                positioning=positioning,
                max_angle_error=self.max_angle_error,
                uncalibrated_angle_factor=self.uncalibrated_angle_factor,
                max_track_length=self.max_track_length,
                minimum_image_observation_count=self.minimum_image_observation_count,
            ),
            component_splitter=ScaleConsistentComponentSplitter(
                max_depth_ratio=self.max_depth_ratio,
                minimum_shared_point_count=self.minimum_shared_point_count,
            ),
            refiner=GlobalRefiner(
                adjuster=ModelAdjuster(parameters=self.adjustment),
                filtering=self.filtering,
                round_count=self.adjustment_round_count,
                initial_error_scale=self.initial_error_scale,
                stable_change_ratio=self.stable_change_ratio,
            ),
            retriangulator=GlobalRetriangulator(
                adjuster=ModelAdjuster(parameters=self.adjustment),
                triangulator=TrackTriangulator(parameters=self.triangulation),
                filtering=self.filtering,
                match_filter=ConsistentMatchFilter(
                    max_error_pixels=self.triangulation.continuation_max_error_pixels,
                    minimum_match_count=self.retriangulation_minimum_match_count,
                ),
                round_count=self.retriangulation_count,
                refinement_count=self.retriangulation_refinement_count,
                refinement_change_ratio=self.retriangulation_change_ratio,
            ),
            image_filter=ImageFilter(parameters=self.filtering),
            minimum_inlier_count=self.minimum_inlier_count,
            minimum_inlier_ratio=self.minimum_inlier_ratio,
            minimum_model_size=self.minimum_model_size,
            max_model_count=self.max_model_count,
        )
