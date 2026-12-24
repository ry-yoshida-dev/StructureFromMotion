from __future__ import annotations

import math

import numpy as np
import pytest

from structure_from_motion import (
    CorrespondenceGraph,
    FilterParameters,
    ObservationFilter,
    ReprojectionErrors,
    TrackTriangulator,
)

from .conftest import true_state
from .synthetic_scene import SyntheticScene


def test_filter_keeps_a_consistent_model(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    before = int(np.count_nonzero(state.is_used))
    removed = ObservationFilter().filter(state)
    assert removed < 0.05 * before
    assert int(np.count_nonzero(state.is_used)) == before - removed


def test_filter_removes_moved_points(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    tracks = np.flatnonzero(state.is_triangulated)[:20]
    state.set_points(tracks, state.points[tracks] + np.array([0.5, 0.0, 0.0]))
    _ = ObservationFilter().filter(state, tracks)
    assert not np.any(state.is_triangulated[tracks])
    table = graph.observations
    assert not np.any(state.is_used[np.isin(table.track_indices, tracks)])
    used = np.flatnonzero(state.is_used)
    assert np.all(ReprojectionErrors.of_used(state, used) <= 4.0)
    assert np.all(state.used_counts[np.flatnonzero(state.is_triangulated)] >= 2)


def test_filter_removes_narrow_points(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    assert state.point_count > 0
    _ = ObservationFilter(
        FilterParameters(minimum_triangulation_angle=math.radians(89.0))
    ).filter(state)
    assert state.point_count == 0


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="max error"):
        _ = FilterParameters(max_error_pixels=-1.0)
