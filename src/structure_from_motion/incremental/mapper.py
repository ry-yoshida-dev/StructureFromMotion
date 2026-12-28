from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import BoolArray

from ..correspondence import CorrespondenceGraph
from ..mapper import Mapper
from ..reconstruction.adjustment import AdjustmentScheduler, ModelAdjuster
from ..reconstruction.filtering import ImageFilter, ObservationFilter
from ..reconstruction.model import ModelExporter, ModelState
from ..reconstruction.triangulation import TrackTriangulator
from ..result import MappedModels, ReconstructedModel
from ..timing import MappingStage, StageTimer
from .initialization import InitializationTrials, ModelInitializer
from .next_view import NextViewSelector
from .registration import ImageRegistrar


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
    after it, until little changes, and then images whose camera turned bogus or
    which lost their points are deregistered. When no image registers any more,
    the finished model is filtered once more regardless of its size, unlike in
    COLMAP, which filters images only from 20 registered images on, and kept if
    it still has enough images; a model grown from the wrong pose of a planar
    pair loses its images to the focal length check here, and the other pose is
    tried. The next model starts from the remaining images, so disconnected
    scenes give several models. ``IncrementalMapperParameters().build_mapper()``
    builds the mapper with COLMAP's defaults.

    As in COLMAP, the tracks join the matches of every verified pair, so one
    consistent wrong pair, such as between the two identical sides of a
    symmetric building, fuses the tracks of both sides; on a ring around a
    half-turn symmetric scene a single such pair turned the model by 170
    degrees. The global mapper joins its tracks only from the pairs that agree
    with the averaged rotations and is unaffected.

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
    image_filter : ImageFilter
        Checks of registered images after global adjustment.
    minimum_model_size : int
        Fewest registered images of a kept model other than the first, lowered
        to half the images of the graph when that is fewer, but not below 2 (see
        :meth:`effective_minimum_model_size`).
    max_model_count : int
        Most models reconstructed.
    max_model_trial_count : int
        Most models started in one pass over the images, kept or not.
    abandon_trial_count : int
        Failed registrations in a row after which a model below the minimum
        model size stops growing (see :meth:`grow`).

    Raises
    ------
    ValueError
        If the minimum model size is less than 2, a model count not positive, or
        the abandon trial count negative.
    """

    initializer: ModelInitializer
    next_view_selector: NextViewSelector
    registrar: ImageRegistrar
    triangulator: TrackTriangulator
    adjuster: ModelAdjuster
    observation_filter: ObservationFilter
    image_filter: ImageFilter
    minimum_model_size: int
    max_model_count: int
    max_model_trial_count: int
    abandon_trial_count: int

    def __post_init__(self) -> None:
        """Validate the model counts."""
        if self.minimum_model_size < 2:
            raise ValueError(
                f"Invalid minimum model size: must be at least 2, got {self.minimum_model_size}."
            )
        for name, count in (
            ("max model count", self.max_model_count),
            ("max model trial count", self.max_model_trial_count),
        ):
            if count < 1:
                raise ValueError(f"Invalid {name}: must be positive, got {count}.")
        if self.abandon_trial_count < 0:
            raise ValueError(
                f"Invalid abandon trial count: must not be negative, got {self.abandon_trial_count}."
            )

    @override
    def reconstruct(
        self, graph: CorrespondenceGraph, timer: StageTimer
    ) -> MappedModels:
        """
        Reconstruct every model the graph supports.

        As in COLMAP's ``IncrementalPipeline::Run``, passes over the images
        repeat with the thresholds of the initial pair relaxed level by level
        (see :meth:`InitializationParameters.relaxed`) until fewer than two
        images remain unregistered or the most models are kept.
        """
        is_available = np.ones(graph.image_count, dtype=np.bool_)
        models: list[ReconstructedModel] = []
        initialization = self.initializer.parameters
        minimum_size = self.effective_minimum_model_size(graph.image_count)
        for relaxation in range(initialization.level_count):
            trials = InitializationTrials(
                graph.image_count, initialization.max_image_trial_count
            )
            for _ in range(self.max_model_trial_count):
                if self._is_finished(models, is_available):
                    break
                state = ModelState(graph, is_available)
                with timer.measure(MappingStage.INITIALIZATION):
                    is_started = self.initializer.initialize(state, trials, relaxation)
                if not is_started:
                    break
                self.grow(state, timer)
                with timer.measure(MappingStage.FILTERING):
                    _ = self.image_filter.filter(state, is_final=True)
                # COLMAP keeps the first model whatever its size.
                if state.registered_count >= (minimum_size if models else 2):
                    models.append(ModelExporter.export(state))
                    is_available &= ~state.is_registered
            if self._is_finished(models, is_available):
                break
        models.sort(key=lambda model: -model.image_count)
        return MappedModels(models, graph)

    def _is_finished(
        self, models: list[ReconstructedModel], is_available: BoolArray
    ) -> bool:
        # Whether no further model may or can be started, as COLMAP stops at its
        # most models or once fewer than two images remain unregistered.
        return (
            len(models) == self.max_model_count
            or int(np.count_nonzero(is_available)) < 2
        )

    def effective_minimum_model_size(self, image_count: int) -> int:
        """
        Return the fewest registered images of a kept model among ``image_count``.

        See :meth:`Mapper.minimum_kept_size`.
        """
        return self.minimum_kept_size(self.minimum_model_size, image_count)

    def grow(self, state: ModelState, timer: StageTimer) -> None:
        """
        Register images into an initialized model until none registers.

        The ranked candidates are tried in order until one registers. As in
        COLMAP's ``IncrementalPipeline::ReconstructSubModel``, a model that is
        still below the minimum model size gives up on a ranking once more than
        ``abandon_trial_count`` candidates failed in a row (COLMAP's
        ``kMinNumInitialRegTrials``), so that a model started from a poor pair
        ends early and the next initial pair is tried.

        Parameters
        ----------
        state : ModelState
            A model with its initial pair.
        timer : StageTimer
            Accumulates the time of each stage.
        """
        registration = self.registrar.parameters
        minimum_size = self.effective_minimum_model_size(state.graph.image_count)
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
            for trial, image in enumerate(cast(list[int], ranked.tolist())):
                with timer.measure(MappingStage.REGISTRATION):
                    is_registered = self.registrar.register(state, image)
                if is_registered:
                    registered = image
                    break
                if (
                    trial >= self.abandon_trial_count
                    and state.registered_count < minimum_size
                ):
                    break
            if registered < 0:
                if len(ranked) == 0 or not scheduler.has_grown(state):
                    break
                # Global refinement may let the remaining images register.
                self.refine_globally(state, timer)
                scheduler.record_global(state)
                if state.registered_count < 2:
                    return
                continue
            with timer.measure(MappingStage.TRIANGULATION):
                _ = self.triangulator.triangulate_image(state, registered)
            self.refine_locally(state, registered, timer)
            if scheduler.is_global_due(state):
                self.refine_globally(state, timer)
                scheduler.record_global(state)
                if state.registered_count < 2:
                    return
        if scheduler.has_grown(state):
            self.refine_globally(state, timer)

    def refine_locally(self, state: ModelState, image: int, timer: StageTimer) -> None:
        """
        Adjust the images around ``image``, then filter and complete their tracks.

        Rounds repeat while they change more than the local change ratio of the
        observations of the adjusted tracks.
        """
        parameters = self.adjuster.parameters
        table = state.graph.observations
        for round_index in range(parameters.local_refinement_count):
            with timer.measure(MappingStage.LOCAL_ADJUSTMENT):
                tracks = self.adjuster.adjust_local(state, image, round_index)
            with timer.measure(MappingStage.FILTERING):
                changed = self.observation_filter.filter(state, tracks)
            observations = table.of_tracks(tracks)
            with timer.measure(MappingStage.TRIANGULATION):
                changed += self.triangulator.continue_tracks(state, observations)
            # COLMAP stops when the changed fraction is below the ratio, or when
            # nothing was adjusted.
            if len(observations) == 0 or (
                changed < parameters.local_refinement_change_ratio * len(observations)
            ):
                break

    def refine_globally(self, state: ModelState, timer: StageTimer) -> None:
        """
        Complete and re-triangulate tracks, adjust, complete, and filter the model.

        Rounds of adjustment, completion, and filtering repeat while they change
        more than the global change ratio of the used observations, as COLMAP's
        global refinement does; images are filtered afterwards.
        """
        parameters = self.adjuster.parameters
        with timer.measure(MappingStage.TRIANGULATION):
            _ = self.triangulator.complete_tracks(state)
            _ = self.triangulator.retriangulate(state)
        for _ in range(parameters.global_refinement_count):
            observation_count = int(np.count_nonzero(state.is_used))
            with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
                self.adjuster.adjust_global(state)
            with timer.measure(MappingStage.TRIANGULATION):
                changed = self.triangulator.complete_tracks(state)
            with timer.measure(MappingStage.FILTERING):
                changed += self.observation_filter.filter(state)
            if observation_count == 0 or (
                changed < parameters.global_refinement_change_ratio * observation_count
            ):
                break
        with timer.measure(MappingStage.FILTERING):
            _ = self.image_filter.filter(state, is_final=False)
