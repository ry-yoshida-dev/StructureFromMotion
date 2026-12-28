from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from array_type import Float64Array

from structure_from_motion import (
    CorrespondenceGraph,
    InitializationParameters,
    InitializationTrials,
    InitialPairMethod,
    ModelInitializer,
    ModelState,
    MostConnectedImageInitialPairSelector,
    PlanarAmbiguityResolver,
    PlanarResolutionMethod,
    RotationLoopPlanarConsistencyScorer,
    StageTimer,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    TwoViewParameters,
    WeightedInliersInitialPairSelector,
)

from .camera_layout import CameraLayout
from .point_layout import PointLayout
from .scene_generator import SceneGenerator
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
        assert pair.geometry.is_pose_resolved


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
    scorer = RotationLoopPlanarConsistencyScorer()
    view_graph = graph.view_graph
    errors = [
        scorer.errors(view_graph, index, is_any_candidate=False)
        for index in range(view_graph.pair_count)
    ]
    measured = np.concatenate([error.ravel() for error in errors])
    assert len(measured) > 0
    assert float(np.max(measured)) < math.radians(0.5)


def _planar_chain_graph(method: PlanarResolutionMethod) -> CorrespondenceGraph:
    scene = SceneGenerator(
        image_count=6,
        point_count=300,
        camera_layout=CameraLayout.FORWARD_MOTION,
        point_layout=PointLayout.PLANE,
        neighbor_count=1,
    ).generate()
    parameters = StructureFromMotionParameters(
        two_view=TwoViewParameters(
            ambiguity_resolver=PlanarAmbiguityResolver(method=method)
        )
    )
    return StructureFromMotionPipeline(parameters).correspondences(
        scene.images, StageTimer()
    )


def test_planar_pose_trust_bounds_the_consistency_error() -> None:
    graph = _planar_chain_graph(PlanarResolutionMethod.PLANE_NORMALS)
    geometries = [pair.geometry for pair in graph.view_graph.pairs]
    assert all(geometry.is_ambiguous for geometry in geometries)
    parameters = InitializationParameters()
    tight = InitializationParameters(max_pose_consistency_error=math.radians(1e-6))
    for geometry in geometries:
        assert geometry.is_pose_resolved
        assert geometry.pose_consistency_error < math.radians(0.5)
        assert parameters.is_planar_pose_trusted(geometry, 0)
        # A bound far below the error fails until relaxed enough.
        assert not tight.is_planar_pose_trusted(geometry, 0)
        assert tight.is_planar_pose_trusted(geometry, 40)


def test_unresolved_pairs_fail_closed() -> None:
    # A chain of planar pairs closes no loop, so the loops resolve no pose.
    graph = _planar_chain_graph(PlanarResolutionMethod.ROTATION_LOOPS)
    pairs = graph.view_graph.pairs
    assert all(not pair.geometry.is_pose_resolved for pair in pairs)
    assert all(math.isinf(pair.geometry.pose_consistency_error) for pair in pairs)
    candidates = WeightedInliersInitialPairSelector().candidates(
        graph, np.ones(graph.image_count, dtype=np.bool_)
    )
    assert len(candidates) == 0
    parameters = InitializationParameters()
    assert not any(
        parameters.is_planar_pose_trusted(pair.geometry, 40) for pair in pairs
    )


def test_trials_bound_candidates_and_images() -> None:
    trials = InitializationTrials(4, max_image_trial_count=2)
    assert trials.is_allowed(0, (0, 1))
    trials.record(0, (0, 1))
    assert not trials.is_allowed(0, (0, 1))
    assert trials.is_allowed(1, (0, 2))
    trials.record(1, (0, 2))
    assert not trials.is_allowed(2, (0, 3))
    assert trials.is_allowed(3, (2, 3))
    assert trials.image_trial_counts.tolist() == [2, 1, 1, 0]


def test_forward_motion_is_limited_until_the_last_relaxation() -> None:
    parameters = InitializationParameters()
    assert parameters.level_count == 5
    assert all(parameters.is_forward_motion_limited(level) for level in range(4))
    assert not parameters.is_forward_motion_limited(4)
    assert InitializationParameters(relaxation_count=0).is_forward_motion_limited(0)


def test_relaxation_halves_thresholds() -> None:
    parameters = InitializationParameters()
    # COLMAP halves the point count, then the angle, twice over.
    assert [parameters.relaxed(level) for level in range(5)] == [
        (100, math.radians(16.0)),
        (50, math.radians(16.0)),
        (50, math.radians(8.0)),
        (25, math.radians(8.0)),
        (25, math.radians(4.0)),
    ]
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
    trials = InitializationTrials(graph.image_count, 2)
    assert ModelInitializer().initialize(state, trials, 0)
    assert state.registered_count == 2
    assert int(np.sum(trials.image_trial_counts)) >= 2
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
    trials = InitializationTrials(graph.image_count, 2)
    assert not initializer.initialize(state, trials, 0)
    assert state.registered_count == 0
    assert state.point_count == 0
    # Every image took part in its trials, and none is tried again.
    assert int(np.max(trials.image_trial_counts)) <= 2
    assert not initializer.initialize(state, trials, 0)


def test_forward_motion_pairs_are_skipped(graph: CorrespondenceGraph) -> None:
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    initializer = ModelInitializer(InitializationParameters(max_forward_motion=1e-9))
    trials = InitializationTrials(graph.image_count, 2)
    assert not initializer.initialize(state, trials, 0)
    assert int(np.sum(trials.image_trial_counts)) == 0
    # The last level of relaxation lifts the limit.
    assert initializer.initialize(state, trials, 4)


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="minimum point count"):
        _ = InitializationParameters(minimum_point_count=0)
