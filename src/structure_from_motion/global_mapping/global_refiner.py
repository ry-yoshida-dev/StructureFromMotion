from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray

from ..reconstruction.adjustment import ModelAdjuster
from ..reconstruction.filtering import FilterParameters, ObservationFilter
from ..reconstruction.model import ModelState
from ..reconstruction.triangulation import TrackTriangulator
from ..timing import MappingStage, StageTimer


@dataclass(frozen=True)
class GlobalRefiner:
    """
    Bundle adjustment of a positioned model with GLOMAP's schedule of filters.

    The model straight from global positioning is first filtered loosely, at
    ``initial_error_scale`` times the reprojection threshold, and by the
    triangulation angle. Then each round adjusts the whole model and filters
    at a threshold that tightens from ``max(3 − round, 1)`` times the
    reprojection threshold to the threshold itself; while the filters since the
    last adjustment have changed at most ``stable_change_ratio`` of the
    tracks, the next, tighter filter runs without a new adjustment, and when
    the tightest filter changes that few the rounds stop. A track counts as
    changed when it loses an observation, as in GLOMAP's
    ``FilterTracksByReprojection``. Then, ``retriangulation_count`` times, the tracks
    are completed and re-triangulated, the model adjusted, filtered at the
    threshold, and adjusted again, and finally filtered at the threshold
    (GLOMAP's ``GlobalMapper::Solve``, steps 6 and 7).

    GLOMAP's threshold is 0.01 in normalized image coordinates, about 10
    pixels at a focal length of 1000 pixels; here it is the pixel threshold of
    ``filtering``, which the incremental mapper uses too. GLOMAP first adjusts
    the positions with the rotations fixed and then both; here both are
    adjusted from the start, with the robust loss and intrinsic refinement of
    the adjuster.

    Parameters
    ----------
    adjuster : ModelAdjuster
        Global bundle adjustment.
    triangulator : TrackTriangulator
        Completion and re-triangulation of tracks.
    filtering : FilterParameters
        Reprojection threshold and minimum triangulation angle.
    round_count : int
        Rounds of adjustment and filtering, GLOMAP's
        ``num_iteration_bundle_adjustment``.
    retriangulation_count : int
        Rounds of re-triangulation and adjustment, GLOMAP's
        ``num_iteration_retriangulation``.
    initial_error_scale : float
        Multiple of the reprojection threshold of the filter before the first
        adjustment.
    stable_change_ratio : float
        Fraction of the tracks the filters may change for the model to count
        as stable.

    Raises
    ------
    ValueError
        If a count is negative, the round count zero, or a ratio not positive
        and finite.
    """

    adjuster: ModelAdjuster
    triangulator: TrackTriangulator
    filtering: FilterParameters
    round_count: int
    retriangulation_count: int
    initial_error_scale: float
    stable_change_ratio: float

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.round_count < 1:
            raise ValueError(
                f"Invalid round count: must be positive, got {self.round_count}."
            )
        if self.retriangulation_count < 0:
            raise ValueError(
                f"Invalid retriangulation count: must not be negative, got {self.retriangulation_count}."
            )
        for name, value in (
            ("initial error scale", self.initial_error_scale),
            ("stable change ratio", self.stable_change_ratio),
        ):
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )

    def refine(self, state: ModelState, timer: StageTimer) -> None:
        """
        Adjust and filter a positioned model in place.

        Parameters
        ----------
        state : ModelState
            A model with registered images and points.
        timer : StageTimer
            Accumulates the time of each stage.
        """
        with timer.measure(MappingStage.FILTERING):
            _ = self.filter(self.initial_error_scale).filter(state)
        round_index = 0
        while round_index < self.round_count:
            with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
                self.adjuster.adjust_global(state)
            track_count = state.point_count
            changed: set[int] = set()
            is_stable = True
            while round_index < self.round_count:
                scale = float(max(3 - round_index, 1))
                was_used = state.is_used.copy()
                with timer.measure(MappingStage.FILTERING):
                    _ = self.filter(scale).filter(state)
                changed.update(self._changed_tracks(state, was_used))
                if len(changed) > self.stable_change_ratio * track_count:
                    is_stable = False
                    break
                round_index += 1
            if is_stable:
                break
            round_index += 1
        with timer.measure(MappingStage.FILTERING):
            _ = self.filter(1.0).filter(state)
        for _ in range(self.retriangulation_count):
            with timer.measure(MappingStage.TRIANGULATION):
                _ = self.triangulator.complete_tracks(state)
                _ = self.triangulator.retriangulate(state)
            with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
                self.adjuster.adjust_global(state)
            with timer.measure(MappingStage.FILTERING):
                _ = self.filter(1.0).filter(state)
            with timer.measure(MappingStage.GLOBAL_ADJUSTMENT):
                self.adjuster.adjust_global(state)
        with timer.measure(MappingStage.FILTERING):
            _ = self.filter(1.0).filter(state)

    def filter(self, scale: float) -> ObservationFilter:
        """Return the observation filter at ``scale`` times the reprojection threshold."""
        return ObservationFilter(
            dataclasses.replace(
                self.filtering,
                max_error_pixels=scale * self.filtering.max_error_pixels,
            )
        )

    @staticmethod
    def _changed_tracks(state: ModelState, was_used: BoolArray) -> list[int]:
        """Return the tracks that lost an observation since ``was_used``."""
        is_dropped = was_used & ~state.is_used
        tracks = state.graph.observations.track_indices[is_dropped]
        return cast(list[int], np.unique(tracks).tolist())
