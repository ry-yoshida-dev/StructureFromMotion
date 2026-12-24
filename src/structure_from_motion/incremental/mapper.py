from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np

from ..correspondence import CorrespondenceGraph
from ..mapper import Mapper
from ..result import ReconstructedModel
from ..timing import MappingStage, StageTimer
from .adjustment import AdjustmentScheduler, ModelAdjuster
from .filtering import ObservationFilter
from .initialization import ModelInitializer
from .model import ModelExport, ModelState
from .next_view import NextViewSelector
from .registration import ImageRegistrar
from .triangulation import TrackTriangulator


@dataclass(frozen=True)
class IncrementalMapper(Mapper):
    """
    Incremental structure from motion in the manner of COLMAP.

    A model starts from the best initial pair and grows one image at a time: the
    next best view is registered by its absolute pose, its tracks are continued
    and new ones triangulated, and local bundle adjustment refines the images
    around it, followed by filtering and completion of the adjusted tracks.
    Global bundle adjustment runs whenever the model has grown by a ratio, with
    re-triangulation of failed tracks before it and filtering and completion
    after it, until little changes. When no image registers any more, the next
    model starts from the remaining images, so disconnected scenes give several
    models. ``IncrementalMapperParameters().build_mapper()`` builds the mapper
    with COLMAP's defaults.

    Parameters
    ----------
    initializer : ModelInitializer
        Start of each model from an image pair.
    next_view_selector : NextViewSelector
        Ranking of the images to register next.
    registrar : ImageRegistrar
        Absolute pose of new images.
    triangulator : TrackTriangulator
        Creation, continuation, and re-triangulation of points.
    adjuster : ModelAdjuster
        Local and global bundle adjustment, with their schedule.
    observation_filter : ObservationFilter
        Checks of observations and points after adjustment.
    minimum_model_size : int
        Fewest registered images of a kept model.
    max_model_count : int
        Most models reconstructed.

    Raises
    ------
    ValueError
        If the minimum model size is less than 2 or the model count not positive.
    """

    initializer: ModelInitializer
    next_view_selector: NextViewSelector
    registrar: ImageRegistrar
    triangulator: TrackTriangulator
    adjuster: ModelAdjuster
    observation_filter: ObservationFilter
    minimum_model_size: int
    max_model_count: int

    def __post_init__(self) -> None:
        """Validate the model counts."""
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
    ) -> list[ReconstructedModel]:
        """
        Reconstruct every model the graph supports.

        When no pair starts the first model, the thresholds of the initial pair
        are relaxed, as COLMAP does.
        """
        is_available = np.ones(graph.image_count, dtype=np.bool_)
        models: list[ReconstructedModel] = []
        relaxation_count = self.initializer.parameters.relaxation_count
        for relaxation in range(relaxation_count + 1):
            tried: set[int] = set()
            while len(models) < self.max_model_count:
                state = ModelState(graph, is_available)
                with timer.measure(MappingStage.INITIALIZATION):
                    is_started = self.initializer.initialize(state, tried, relaxation)
                if not is_started:
                    break
                self.grow(state, timer)
                if state.registered_count >= self.minimum_model_size:
                    models.append(ModelExport.of(state))
                    is_available &= ~state.is_registered
            if models:
                break
        models.sort(key=lambda model: -model.image_count)
        return models

    def grow(self, state: ModelState, timer: StageTimer) -> None:
        """
        Register images into an initialized model until none registers.

        Parameters
        ----------
        state : ModelState
            A model with its initial pair.
        timer : StageTimer
            Accumulates the time of each stage.
        """
        registration = self.registrar.parameters
        scheduler = AdjustmentScheduler(self.adjuster.parameters)
        scheduler.record_global(state)
        while True:
            with timer.measure(MappingStage.NEXT_VIEW_SELECTION):
                ranked = self.next_view_selector.rank(
                    state,
                    registration.minimum_inlier_count,
                    registration.max_failure_count,
                )
            registered = -1
            for image in cast(list[int], ranked.tolist()):
                with timer.measure(MappingStage.REGISTRATION):
                    is_registered = self.registrar.register(state, image)
                if is_registered:
                    registered = image
                    break
            if registered < 0:
                if len(ranked) == 0 or not scheduler.has_grown(state):
                    break
                # Global refinement may let the remaining images register.
                self.refine_globally(state, timer)
                scheduler.record_global(state)
                continue
            with timer.measure(MappingStage.TRIANGULATION):
                _ = self.triangulator.triangulate_image(state, registered)
            self.refine_locally(state, registered, timer)
            if scheduler.is_global_due(state):
                self.refine_globally(state, timer)
                scheduler.record_global(state)
        if scheduler.has_grown(state):
            self.refine_globally(state, timer)

    def refine_locally(self, state: ModelState, image: int, timer: StageTimer) -> None:
        """
        Adjust the images around ``image``, then filter and complete their tracks.

        Rounds repeat while they change more than the change ratio of the
        observations.
        """
        parameters = self.adjuster.parameters
        table = state.graph.observations
        for _ in range(parameters.local_refinement_count):
            with timer.measure(MappingStage.LOCAL_ADJUSTMENT):
                tracks = self.adjuster.adjust_local(state, image)
            with timer.measure(MappingStage.FILTERING):
                changed = self.observation_filter.filter(state, tracks)
            is_adjusted = np.zeros(table.track_count, dtype=np.bool_)
            is_adjusted[tracks] = True
            observations = np.flatnonzero(is_adjusted[table.track_indices])
            with timer.measure(MappingStage.TRIANGULATION):
                changed += self.triangulator.continue_tracks(state, observations)
            if changed <= parameters.refinement_change_ratio * max(
                len(observations), 1
            ):
                break

    def refine_globally(self, state: ModelState, timer: StageTimer) -> None:
        """
        Re-triangulate failed tracks, then adjust, filter, and complete the model.

        Rounds repeat while they change more than the change ratio of the used
        observations.
        """
        parameters = self.adjuster.parameters
        with timer.measure(MappingStage.TRIANGULATION):
            _ = self.triangulator.retriangulate(state)
        for _ in range(parameters.global_refinement_count):
            observation_count = int(np.count_nonzero(state.is_used))
            with timer.measure(MappingStage.TRIANGULATION):
                changed = self.triangulator.complete_tracks(state)
            with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
                self.adjuster.adjust_global(state)
            with timer.measure(MappingStage.FILTERING):
                changed += self.observation_filter.filter(state)
            if changed <= parameters.refinement_change_ratio * max(
                observation_count, 1
            ):
                break
