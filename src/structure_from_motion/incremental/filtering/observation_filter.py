from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import IntegerArray
from multi_view_geometry import RayTriangulator, TriangulationMethod, ViewRays

from ..state import ModelState, ReprojectionErrors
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
        table = state.graph.observations
        is_checked = state.is_used.copy()
        if tracks is not None:
            is_track_checked = np.zeros(table.track_count, dtype=np.bool_)
            is_track_checked[tracks] = True
            is_checked &= is_track_checked[table.track_indices]
        checked = np.flatnonzero(is_checked)
        before = len(checked)
        errors = ReprojectionErrors.of_used(state, checked)
        state.discard(checked[~(errors <= self.parameters.max_error_pixels)])
        checked_tracks = np.unique(table.track_indices[checked])
        state.remove_points(checked_tracks[state.used_counts[checked_tracks] < 2])
        remaining = checked[state.is_used[checked]]
        if len(remaining) > 0:
            track_ids, local = np.unique(
                table.track_indices[remaining], return_inverse=True
            )
            centers, _ = state.world_rays(remaining)
            # Rays from the centers through the points meet exactly at the points, so
            # the midpoint reproduces them and reports their triangulation angles.
            angles = (
                RayTriangulator(method=TriangulationMethod.MIDPOINT, iterations=0)
                .triangulate(
                    ViewRays(centers, state.points[track_ids][local] - centers),
                    local,
                    len(track_ids),
                )
                .triangulation_angles
            )
            state.remove_points(
                track_ids[angles < self.parameters.minimum_triangulation_angle]
            )
        return before - int(np.count_nonzero(state.is_used[checked]))
