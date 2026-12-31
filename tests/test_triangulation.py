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
    assert np.all(ReprojectionErrors.compute_used(state, used_observations) <= 4.0)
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
    # Image 6 shares with image 2 tracks that no other registered image sees.
    state.register(
        6,
        cast(Float64Array, scene.rotations[6]),
        cast(Float64Array, scene.translations[6]),
    )
    used = int(np.count_nonzero(state.is_used))
    points = state.point_count
    created = triangulator.triangulate_image(state, 6)
    assert created > 0
    assert int(np.count_nonzero(state.is_used)) == used + created
    assert state.point_count > points


def test_retriangulation_targets_under_reconstructed_pairs(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2])
    triangulator = TrackTriangulator()
    _ = triangulator.create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    pairs = graph.view_graph.pairs
    registered = [
        index
        for index, pair in enumerate(pairs)
        if pair.first_image in {0, 1, 2} and pair.second_image in {0, 1, 2}
    ]
    # A well reconstructed model has no under-reconstructed pair.
    assert triangulator.retriangulate(state) == 0
    trials = state.retriangulation_trials
    assert int(np.sum(trials)) == 0
    # Removing most points leaves the pairs under-reconstructed.
    tracks = np.flatnonzero(state.is_triangulated)
    state.remove_points(tracks[: int(0.9 * len(tracks))])
    used = int(np.count_nonzero(state.is_used))
    restored = triangulator.retriangulate(state)
    assert restored > 0
    assert int(np.count_nonzero(state.is_used)) == used + restored
    trial_list = cast(list[int], trials.tolist())
    assert all(trial_list[index] == 1 for index in registered)
    # Each pair is re-triangulated at most once.
    state.remove_points(np.flatnonzero(state.is_triangulated))
    assert triangulator.retriangulate(state) == 0


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="creation max error"):
        _ = TriangulationParameters(creation_max_error_pixels=0.0)
    with pytest.raises(ValueError, match="trimming rounds"):
        _ = TriangulationParameters(trimming_rounds=-1)
