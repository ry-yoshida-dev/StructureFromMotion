from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from array_type import Float64Array

from structure_from_motion import (
    CorrespondenceGraph,
    InitializationParameters,
    InitialPairMethod,
    ModelInitializer,
    ModelState,
    MostConnectedImageInitialPairSelector,
    RotationLoopCheck,
    WeightedInliersInitialPairSelector,
)

from .synthetic_scene import SyntheticScene


def _relative(rotations: Float64Array, first: int, second: int) -> Float64Array:
    return rotations[[second]] @ np.swapaxes(rotations[[first]], -1, -2)


@pytest.mark.parametrize(
    "selector",
    [WeightedInliersInitialPairSelector(), MostConnectedImageInitialPairSelector()],
)
def test_candidates_are_available_pairs(
    graph: CorrespondenceGraph,
    selector: WeightedInliersInitialPairSelector
    | MostConnectedImageInitialPairSelector,
) -> None:
    is_available = np.ones(graph.image_count, dtype=np.bool_)
    is_available[0] = False
    candidates = selector.candidates(graph, is_available)
    pairs = graph.view_graph.pairs
    indices = cast(list[int], candidates.tolist())
    assert len(indices) > 0
    assert len(set(indices)) == len(indices)
    for index in indices:
        pair = pairs[index]
        assert pair.first_image != 0
        assert pair.second_image != 0
        assert pair.geometry.configuration.is_translation_determined


def test_weighted_inliers_prefers_wide_pairs(graph: CorrespondenceGraph) -> None:
    selector = WeightedInliersInitialPairSelector(angle_scale=math.radians(16.0))
    candidates = selector.candidates(graph, np.ones(graph.image_count, dtype=np.bool_))
    pairs = graph.view_graph.pairs
    scores = [
        pairs[index].geometry.inlier_count
        * min(
            1.0, pairs[index].geometry.median_triangulation_angle / math.radians(16.0)
        )
        for index in cast(list[int], candidates.tolist())
    ]
    assert scores == sorted(scores, reverse=True)


def test_most_connected_image_starts_from_the_best_connected_image(
    graph: CorrespondenceGraph,
) -> None:
    candidates = MostConnectedImageInitialPairSelector().candidates(
        graph, np.ones(graph.image_count, dtype=np.bool_)
    )
    first = graph.view_graph.pairs[cast(list[int], candidates.tolist())[0]]
    counts = np.bincount(
        graph.observations.image_indices, minlength=graph.image_count
    ).tolist()
    assert max(counts[first.first_image], counts[first.second_image]) == max(counts)


def test_rotation_loops_are_consistent(graph: CorrespondenceGraph) -> None:
    check = RotationLoopCheck(max_error=math.radians(2.0))
    errors = [
        check.median_error(graph, index) for index in range(graph.view_graph.pair_count)
    ]
    finite = [error for error in errors if math.isfinite(error)]
    assert len(finite) > 0
    assert max(finite) < math.radians(0.5)
    assert all(
        check.is_consistent(graph, index)
        for index in range(graph.view_graph.pair_count)
    )


def test_relaxation_halves_thresholds() -> None:
    parameters = InitializationParameters()
    assert parameters.relaxed(0) == (100, math.radians(16.0))
    assert parameters.relaxed(2) == (25, math.radians(4.0))
    assert parameters.build_selector().__class__ is WeightedInliersInitialPairSelector
    most_connected = InitializationParameters(
        method=InitialPairMethod.MOST_CONNECTED_IMAGE
    )
    assert (
        most_connected.build_selector().__class__
        is MostConnectedImageInitialPairSelector
    )


def test_initialize(scene: SyntheticScene, graph: CorrespondenceGraph) -> None:
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    tried: set[int] = set()
    assert ModelInitializer().initialize(state, tried, 0)
    assert state.registered_count == 2
    assert len(tried) >= 1
    assert state.point_count >= 100
    first, second = state.registration_order
    relative = _relative(state.rotations, first, second)
    true_relative = _relative(scene.rotations, first, second)
    assert np.max(np.abs(relative - true_relative)) < 2e-3


def test_initialize_fails_with_impossible_thresholds(
    graph: CorrespondenceGraph,
) -> None:
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    initializer = ModelInitializer(
        InitializationParameters(minimum_point_count=100_000)
    )
    assert not initializer.initialize(state, set(), 0)
    assert state.registered_count == 0


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="minimum point count"):
        _ = InitializationParameters(minimum_point_count=0)
