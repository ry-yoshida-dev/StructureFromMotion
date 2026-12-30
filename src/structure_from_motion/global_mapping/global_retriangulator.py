from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import Float64Array

from ..correspondence import CorrespondenceGraph
from ..reconstruction.adjustment import ModelAdjuster
from ..reconstruction.filtering import FilterParameters, ObservationFilter
from ..reconstruction.model import ModelState
from ..reconstruction.triangulation import TrackTriangulator
from ..timing import MappingStage, StageTimer
from .consistent_match_filter import ConsistentMatchFilter


@dataclass(frozen=True)
class GlobalRetriangulator:
    """
    Re-triangulation of refined models from every verified pair, GLOMAP's step 7.

    GLOMAP's ``RetriangulateTracks`` deletes the points of the model and
    triangulates them anew with COLMAP from every pair of the database, not
    only from the pairs that rotation averaging kept; then, up to
    ``ba_global_max_refinements`` times, it adjusts the points with the poses
    and intrinsics held, completes and merges the tracks, and filters the
    points, until they change fewer than ``ba_global_max_refinement_change``
    of the observations; then it adjusts the whole model, filters it, and
    adjusts it again. Here, in each round, the tracks are joined anew from the
    matches of every verified pair that agree with the models
    (:class:`ConsistentMatchFilter`), each model's points are triangulated on
    them, and the same schedule follows, with the filters of ``filtering``
    in place of COLMAP's ``FilterPoints`` thresholds of 4 pixels and 1.5
    degrees.

    Parameters
    ----------
    adjuster : ModelAdjuster
        Adjustment of the points and of the whole model.
    triangulator : TrackTriangulator
        Creation and completion of the points.
    filtering : FilterParameters
        Reprojection threshold and minimum triangulation angle of the filters.
    match_filter : ConsistentMatchFilter, optional
        The matches that join the tracks.
    round_count : int, default 1
        Rounds of re-triangulation, GLOMAP's ``num_iteration_retriangulation``.
    refinement_count : int, default 5
        Most rounds of point adjustment, completion, and filtering, COLMAP's
        ``ba_global_max_refinements``.
    refinement_change_ratio : float, default 0.0005
        Fraction of the observations that completion and filtering may change
        for the refinement rounds to stop, COLMAP's
        ``ba_global_max_refinement_change``.

    Raises
    ------
    ValueError
        If a count is negative or the ratio not positive and finite.
    """

    adjuster: ModelAdjuster
    triangulator: TrackTriangulator
    filtering: FilterParameters
    match_filter: ConsistentMatchFilter = field(default_factory=ConsistentMatchFilter)
    round_count: int = 1
    refinement_count: int = 5
    refinement_change_ratio: float = 0.0005

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, count in (
            ("round count", self.round_count),
            ("refinement count", self.refinement_count),
        ):
            if count < 0:
                raise ValueError(f"Invalid {name}: must not be negative, got {count}.")
        if not (
            math.isfinite(self.refinement_change_ratio)
            and self.refinement_change_ratio > 0.0
        ):
            raise ValueError(
                f"Invalid refinement change ratio: must be positive and finite, got {self.refinement_change_ratio}."
            )

    def retriangulate(
        self,
        graph: CorrespondenceGraph,
        states: Sequence[ModelState],
        timer: StageTimer,
    ) -> tuple[CorrespondenceGraph, list[ModelState]]:
        """
        Return the models triangulated anew on the graph of their agreeing matches.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Every verified pair.
        states : Sequence[ModelState]
            Refined models, each registering images no other one registers.
        timer : StageTimer
            Accumulates the time of each stage.

        Returns
        -------
        tuple[CorrespondenceGraph, list[ModelState]]
            The graph whose tracks the models index, and the models; without
            a round, the graph of the given models, and without a model, the
            given graph.
        """
        current = list(states)
        if not current:
            return (graph, current)
        retriangulated = current[0].graph
        for _ in range(self.round_count):
            with timer.measure(MappingStage.CORRESPONDENCE_GRAPH):
                retriangulated = graph.rebuilt(
                    self.match_filter.view_graph(graph, current), graph.intrinsics
                )
            current = [
                self._triangulated(retriangulated, state, timer) for state in current
            ]
        return (retriangulated, current)

    def _triangulated(
        self, graph: CorrespondenceGraph, model: ModelState, timer: StageTimer
    ) -> ModelState:
        state = ModelState(graph, model.is_available.copy())
        for image in model.registration_order:
            state.register(
                image,
                cast(Float64Array, model.rotations[image]),
                cast(Float64Array, model.translations[image]),
            )
        for index, intrinsic in enumerate(model.intrinsics):
            state.set_intrinsic(index, intrinsic)
        filtering = ObservationFilter(self.filtering)
        with timer.measure(MappingStage.TRIANGULATION):
            _ = self.triangulator.create_points(
                state,
                np.arange(graph.observations.track_count),
                self.triangulator.parameters.creation_max_error_pixels,
            )
        for _ in range(self.refinement_count):
            observation_count = int(np.count_nonzero(state.is_used))
            with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
                self.adjuster.adjust_points(state)
            with timer.measure(MappingStage.TRIANGULATION):
                changed = self.triangulator.complete_tracks(state)
            with timer.measure(MappingStage.FILTERING):
                changed += filtering.filter(state)
            if changed < self.refinement_change_ratio * observation_count:
                break
        with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
            self.adjuster.adjust_global(state)
        with timer.measure(MappingStage.FILTERING):
            _ = filtering.filter(state)
        with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
            self.adjuster.adjust_global(state)
        return state
