from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np

from ..correspondence import CorrespondenceGraph
from ..mapper import Mapper
from ..reconstruction.filtering import ImageFilter
from ..reconstruction.model import ModelExporter, ModelState
from ..result import MappedModels, ReconstructedModel
from ..timing import MappingStage, StageTimer
from .agreeing_pair_selector import AgreeingPairSelector
from .global_refiner import GlobalRefiner
from .global_retriangulator import GlobalRetriangulator
from .relative_motions import RelativeMotions
from .rotation_estimator import GlobalRotationEstimator
from .scale_consistent_component_splitter import ScaleConsistentComponentSplitter
from .track_positioner import TrackPositioner
from .view_graph_calibrator import ViewGraphCalibrator


@dataclass(frozen=True)
class GlobalMapper(Mapper):
    """
    Global structure from motion in the manner of GLOMAP.

    Every image is placed at once instead of one at a time (Pan, Baráth,
    Pollefeys, and Schönberger, "Global Structure-from-Motion Revisited", ECCV
    2024): the relative rotations of the verified pairs are averaged, twice,
    with the pairs that disagree dropped in between; the matches of the pairs
    that agree, including planar pairs whose ambiguity the averaged rotations
    resolve, are joined into tracks anew, as GLOMAP's ``TrackEngine`` does, so
    that a dropped wrong pair fuses no tracks; their rays position the cameras
    and points jointly; each parallel rigid component of the result, split
    where only points at inconsistent depths hold it together, starts a model
    with the observations that agree with it; bundle adjustment with
    GLOMAP's schedule of filters refines it; and, as GLOMAP's
    ``RetriangulateTracks`` does, its points are triangulated anew from every
    verified pair, so that the pairs averaging dropped close the loops they
    belong to again, with the matches that disagree with the models left out.
    The models index the tracks of that last graph, which :meth:`reconstruct`
    returns with them.
    ``GlobalMapperParameters().build_mapper()`` builds the mapper with GLOMAP's
    defaults.

    First, as GLOMAP does, the focal lengths that are not known are calibrated
    from the verified pairs and the relative poses estimated anew with them.
    Unlike GLOMAP, which keeps only the largest connected component, every
    component of at least the minimum size gives a model, as with the
    incremental mapper.

    Parameters
    ----------
    view_graph_calibrator : ViewGraphCalibrator or None
        Calibration of the focal lengths that are not known, and the relative
        poses they imply; None skips it.
    rotation_estimator : GlobalRotationEstimator
        Rotation averaging and the filtering of disagreeing pairs.
    pair_selector : AgreeingPairSelector
        The pairs trusted after rotation averaging, whose matches are joined
        into the tracks of the models.
    track_positioner : TrackPositioner
        Global positioning and the start of each model.
    component_splitter : ScaleConsistentComponentSplitter
        The split of the rigid components of the positioning, each of which
        starts a model.
    refiner : GlobalRefiner
        Bundle adjustment and filtering of each positioned model.
    retriangulator : GlobalRetriangulator
        Re-triangulation of the refined models from every verified pair.
    image_filter : ImageFilter
        Checks of the images of a refined model.
    minimum_inlier_count : int
        Fewest inlier matches of a pair used for rotations.
    minimum_inlier_ratio : float
        Smallest fraction of its putative matches that the inliers of a pair
        used for rotations make up.
    minimum_model_size : int
        Fewest images of a kept model other than the first, lowered to half the
        images of the graph when that is fewer, but not below 2.
    max_model_count : int
        Most models returned.

    Raises
    ------
    ValueError
        If the inlier count is negative, the inlier ratio outside [0, 1], the
        minimum model size less than 2, or the model count not positive.
    """

    view_graph_calibrator: ViewGraphCalibrator | None
    rotation_estimator: GlobalRotationEstimator
    pair_selector: AgreeingPairSelector
    track_positioner: TrackPositioner
    component_splitter: ScaleConsistentComponentSplitter
    refiner: GlobalRefiner
    retriangulator: GlobalRetriangulator
    image_filter: ImageFilter
    minimum_inlier_count: int
    minimum_inlier_ratio: float
    minimum_model_size: int
    max_model_count: int

    def __post_init__(self) -> None:
        """Validate the counts."""
        if self.minimum_inlier_count < 0:
            raise ValueError(
                f"Invalid minimum inlier count: must not be negative, got {self.minimum_inlier_count}."
            )
        if not 0.0 <= self.minimum_inlier_ratio <= 1.0:
            raise ValueError(
                f"Invalid minimum inlier ratio: must lie in [0, 1], got {self.minimum_inlier_ratio}."
            )
        if self.minimum_model_size < 2:
            raise ValueError(
                f"Invalid minimum model size: must be at least 2, got {self.minimum_model_size}."
            )
        if self.max_model_count < 1:
            raise ValueError(
                f"Invalid max model count: must be positive, got {self.max_model_count}."
            )

    @override
    def reconstruct(
        self, graph: CorrespondenceGraph, timer: StageTimer
    ) -> MappedModels:
        """
        Reconstruct every model the graph supports.

        The models index the tracks of the graph, with calibrated intrinsics,
        joined from the matches of its pairs that agree with the models, which
        the result returns with them.
        """
        image_count = graph.image_count
        if self.view_graph_calibrator is not None:
            with timer.measure(MappingStage.VIEW_GRAPH_CALIBRATION):
                graph = self.view_graph_calibrator.calibrate(graph)
        motions = RelativeMotions.from_graph(
            graph, self.minimum_inlier_count, self.minimum_inlier_ratio
        )
        with timer.measure(MappingStage.ROTATION_AVERAGING):
            estimate = self.rotation_estimator.estimate(motions, image_count)
            is_trusted = self.pair_selector.mask(graph, motions, estimate)
        with timer.measure(MappingStage.CORRESPONDENCE_GRAPH):
            trusted = graph.restricted(is_trusted)
        with timer.measure(MappingStage.GLOBAL_POSITIONING):
            positioned = self.track_positioner.position(
                ModelState(trusted, np.ones(image_count, dtype=np.bool_)), estimate
            )
            is_agreeing = self.track_positioner.agreeing(trusted, positioned)
            components = self.component_splitter.component_images(
                positioned,
                trusted.observations.image_indices[positioned.observations],
                is_agreeing,
                2,
            )
        minimum_size = self.minimum_kept_size(self.minimum_model_size, image_count)
        states: list[ModelState] = []
        for images in components:
            # As the incremental mapper, the first model is kept whatever its
            # size; the components come largest first, so after it none that
            # is already too small can give a model.
            if len(states) == self.max_model_count or (
                states and len(images) < minimum_size
            ):
                break
            is_available = np.zeros(image_count, dtype=np.bool_)
            is_available[images] = True
            state = ModelState(trusted, is_available)
            with timer.measure(MappingStage.GLOBAL_POSITIONING):
                self.track_positioner.seed(state, positioned, estimate, images)
            self.refiner.refine(state, timer)
            if state.registered_count >= (minimum_size if states else 2):
                states.append(state)
        final_graph, states = self.retriangulator.retriangulate(graph, states, timer)
        models: list[ReconstructedModel] = []
        for state in states:
            with timer.measure(MappingStage.FILTERING):
                _ = self.image_filter.filter(state, is_final=True)
            if state.registered_count >= (minimum_size if models else 2):
                models.append(ModelExporter.export(state))
        models.sort(key=lambda model: -model.image_count)
        return MappedModels(models, final_graph)
