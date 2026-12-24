from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import Float64Array

from structure_from_motion import (
    CorrespondenceGraph,
    ReprojectionErrors,
    TrackTriangulator,
    TriangulationParameters,
)

from .axis_rotation import AxisRotation
from .conftest import true_state
from .synthetic_scene import SyntheticScene


def _true_points(scene: SyntheticScene, graph: CorrespondenceGraph) -> Float64Array:
    table = graph.observations
    starts = table.track_offsets[:-1]
    images = cast(list[int], table.image_indices[starts].tolist())
    keypoints = cast(list[int], table.keypoint_indices[starts].tolist())
    owners = np.array(
        [
            scene.keypoint_points[image][keypoint]
            for image, keypoint in zip(images, keypoints, strict=True)
        ],
        dtype=np.int64,
    )
    return scene.points[owners]


def test_create_points_triangulates_tracks(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    used = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    tracks = np.flatnonzero(state.is_triangulated)
    assert len(tracks) > 150
    assert used == int(np.count_nonzero(state.is_used))
    assert np.all(state.used_counts[tracks] >= 2)
    errors = np.linalg.norm(
        state.points[tracks] - _true_points(scene, graph)[tracks], axis=1
    )
    assert np.median(errors) < 2e-2
    used_observations = np.flatnonzero(state.is_used)
    assert np.all(ReprojectionErrors.of_used(state, used_observations) <= 4.0)
    assert np.all(
        state.is_registered[graph.observations.image_indices[used_observations]]
    )


def test_create_points_trims_outlying_observations(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    # Turn one camera by 5 degrees about its center: its observations become outliers.
    turn = AxisRotation.matrix(0, 5.0)
    state.set_poses(
        np.array([3]), turn @ scene.rotations[[3]], scene.translations[[3]] @ turn.T
    )
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    table = graph.observations
    assert state.point_count > 100
    assert not np.any(state.is_used[table.image_indices == 3])


def test_continue_and_complete(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2])
    triangulator = TrackTriangulator()
    _ = triangulator.create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    before = int(np.count_nonzero(state.is_used))
    state.register(
        3,
        cast(Float64Array, scene.rotations[3]),
        cast(Float64Array, scene.translations[3]),
    )
    continued = triangulator.continue_tracks(state, graph.observations.of_image(3))
    assert continued > 50
    assert int(np.count_nonzero(state.is_used)) == before + continued
    assert triangulator.complete_tracks(state) == 0
    created = triangulator.triangulate_image(state, 3)
    assert created >= 0
    assert triangulator.retriangulate(state) >= 0


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="creation max error"):
        _ = TriangulationParameters(creation_max_error_pixels=0.0)
    with pytest.raises(ValueError, match="trimming rounds"):
        _ = TriangulationParameters(trimming_rounds=-1)
