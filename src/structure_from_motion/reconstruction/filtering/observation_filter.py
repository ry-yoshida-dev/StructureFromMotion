from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import IndexArray, IntegerArray
from multi_view_geometry import TriangulationAngles

from ..model import ModelState, ReprojectionErrors
from .parameters import FilterParameters


@dataclass(frozen=True)
class ObservationFilter:
    """
    Discard observations that no longer fit and points that are poorly determined.

    Parameters
    ----------
    parameters : FilterParameters, optional
        Thresholds of the checks.
    """

    parameters: FilterParameters = field(default_factory=FilterParameters)

    def filter(self, state: ModelState, tracks: IntegerArray | None = None) -> int:
        """
        Check the used observations of ``tracks``, or of every track.

        Observations whose reprojection error exceeds the threshold stop being
        used; points left with fewer than two used observations, or whose rays
        meet at less than the minimum triangulation angle, are removed.

        Returns
        -------
        int
            Number of observations that stopped being used.
        """
        checked = self._checked(state, tracks)
        before = len(checked)
        self._filter_errors(state, checked, tracks)
        remaining = checked[state.is_used[checked]]
        if len(remaining) > 0:
            table = state.graph.observations
            track_ids, local = np.unique(
                table.track_indices[remaining], return_inverse=True
            )
            centers, _ = state.world_rays(remaining)
            angles = TriangulationAngles.largest(
                state.points[track_ids][local] - centers, local, len(track_ids)
            )
            state.remove_points(
                track_ids[angles < self.parameters.minimum_triangulation_angle]
            )
        return before - int(np.count_nonzero(state.is_used[checked]))

    def filter_errors(
        self, state: ModelState, tracks: IntegerArray | None = None
    ) -> int:
        """
        Check the reprojection errors only, as GLOMAP's ``FilterTracksByReprojection``.

        Observations whose reprojection error exceeds the threshold stop being
        used, and points left with fewer than two used observations are
        removed; the triangulation angle is not checked.

        Returns
        -------
        int
            Number of observations that stopped being used.
        """
        checked = self._checked(state, tracks)
        before = len(checked)
        self._filter_errors(state, checked, tracks)
        return before - int(np.count_nonzero(state.is_used[checked]))

    def _filter_errors(
        self, state: ModelState, checked: IndexArray, tracks: IntegerArray | None
    ) -> None:
        errors = ReprojectionErrors.compute_used(state, checked)
        state.discard(checked[~(errors <= self.parameters.max_error_pixels)])
        # Adjustment may already have dropped every observation of a point, so
        # the points come from the tracks, not from their used observations.
        points = np.flatnonzero(state.is_triangulated) if tracks is None else tracks
        state.remove_points(points[state.used_counts[points] < 2])

    @staticmethod
    def _checked(state: ModelState, tracks: IntegerArray | None) -> IndexArray:
        if tracks is None:
            return np.flatnonzero(state.is_used)
        table = state.graph.observations
        candidates = table.of_tracks(np.unique(tracks))
        return candidates[state.is_used[candidates]]
