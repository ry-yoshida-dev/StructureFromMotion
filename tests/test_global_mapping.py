from __future__ import annotations

import dataclasses
import math
from typing import cast

import numpy as np
import pytest
from array_type import Float64Array
from view_graph import ImagePair, ViewGraph

from structure_from_motion import (
    AgreeingPairs,
    CorrespondenceGraph,
    FilterParameters,
    GlobalMapper,
    GlobalMapperParameters,
    GlobalRefiner,
    GlobalRotationEstimator,
    IncrementalMapperParameters,
    MapperMethod,
    MappingStage,
    ModelAdjuster,
    ModelState,
    RelativeMotions,
    StageTimer,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    SupportedObservations,
    TrackPositioner,
    TrackTriangulator,
)

from .accuracy import Accuracy
from .camera_layout import CameraLayout
from .point_layout import PointLayout
from .scenarios import SCENARIOS, degenerate_inputs
from .scene_generator import SceneGenerator
from .synthetic_scene import SyntheticScene

GLOBAL = StructureFromMotionParameters(mapper=MapperMethod.GLOBAL.build())


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_accuracy(name: str) -> None:
    # The thresholds of the incremental mapper; measured, the global mapper is
    # within 30 percent of its errors on every scenario.
    scenario = SCENARIOS[name]
    scene = scenario.generator.generate()
    result = StructureFromMotionPipeline(GLOBAL).reconstruct(scene.images)
    assert result.registration_ratio == 1.0
    assert len(result.models) == 1
    model = result.models[0]
    accuracy = Accuracy.of(model, scene)
    assert accuracy.max_rotation_error_degrees < scenario.max_rotation_error_degrees
    assert accuracy.max_center_error < scenario.max_center_error
    assert model.mean_reprojection_error < scenario.max_reprojection_error
    assert model.point_count > 0.5 * scenario.generator.point_count
    assert result.timings.of(MappingStage.ROTATION_AVERAGING) > 0.0
    assert result.timings.of(MappingStage.GLOBAL_POSITIONING) > 0.0
    assert result.timings.of(MappingStage.REGISTRATION) == 0.0


def test_disconnected_components_give_one_model_each() -> None:
    scene = SceneGenerator(
        image_count=24, point_count=600, component_count=3
    ).generate()
    parameters = StructureFromMotionParameters(
        mapper=GlobalMapperParameters(minimum_model_size=8)
    )
    result = StructureFromMotionPipeline(parameters).reconstruct(scene.images)
    assert [model.image_count for model in result.models] == [8, 8, 8]
    for index, model in enumerate(result.models):
        assert len(np.unique(scene.image_components[model.image_indices])) == 1
        assert np.all(np.equal(result.image_models[model.image_indices], index))
        accuracy = Accuracy.of(model, scene)
        assert accuracy.max_rotation_error_degrees < 0.1
        assert accuracy.max_center_error < 2e-3


def test_the_model_count_is_limited() -> None:
    scene = SceneGenerator(
        image_count=24, point_count=600, component_count=3
    ).generate()
    parameters = StructureFromMotionParameters(
        mapper=GlobalMapperParameters(minimum_model_size=8, max_model_count=1)
    )
    result = StructureFromMotionPipeline(parameters).reconstruct(scene.images)
    assert len(result.models) == 1
    assert result.registered_image_count == 8


@pytest.mark.parametrize("name", list(degenerate_inputs()))
def test_degenerate_inputs_give_no_model(name: str) -> None:
    result = StructureFromMotionPipeline(GLOBAL).reconstruct(degenerate_inputs()[name])
    assert result.models == ()
    assert result.registration_ratio == 0.0


def test_the_method_builds_each_mapper() -> None:
    assert isinstance(MapperMethod.INCREMENTAL.build(), IncrementalMapperParameters)
    assert isinstance(MapperMethod.GLOBAL.build().build_mapper(0), GlobalMapper)
    assert isinstance(
        StructureFromMotionParameters().mapper, IncrementalMapperParameters
    )


def test_defaults_follow_glomap() -> None:
    parameters = GlobalMapperParameters()
    assert parameters.max_rotation_error == math.radians(10.0)
    assert parameters.rotation_round_count == 2
    assert not parameters.is_rotation_weighted
    assert parameters.minimum_inlier_count == 30
    assert parameters.max_angle_error == math.radians(1.0)
    assert parameters.max_track_length == 25
    assert parameters.filtering.minimum_triangulation_angle == math.radians(1.0)
    assert parameters.adjustment_round_count == 3
    assert parameters.retriangulation_count == 1
    assert parameters.initial_error_scale == 10.0
    assert parameters.stable_change_ratio == 0.001
    assert parameters.adjustment.global_adjuster.max_iterations == 200


def test_rotation_averaging_drops_a_wrong_motion(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    motions = RelativeMotions.of(graph, 30)
    rotations = motions.rotations.copy()
    angle = math.radians(40.0)
    turn = np.array(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    rotations[0] = turn @ rotations[0]
    corrupted = dataclasses.replace(motions, rotations=rotations)
    estimate = GlobalRotationEstimator().estimate(corrupted, graph.image_count)
    assert not estimate.is_motion_kept[0]
    assert np.all(estimate.is_motion_kept[1:])
    assert estimate.component_count == 1
    relative = cast(
        list[Float64Array],
        list(np.swapaxes(scene.rotations, -1, -2) @ estimate.rotations),
    )
    errors = [AgreeingPairs.angle(rotation, relative[0]) for rotation in relative]
    assert math.degrees(max(errors)) < 0.1


def test_trusted_pairs_support_the_observations(graph: CorrespondenceGraph) -> None:
    motions = RelativeMotions.of(graph, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    is_trusted = AgreeingPairs(math.radians(10.0), 30).mask(graph, motions, estimate)
    assert np.all(is_trusted[motions.pair_indices])
    is_supported = SupportedObservations.mask(graph, is_trusted)
    assert np.all(is_supported)
    none = SupportedObservations.mask(graph, np.zeros_like(is_trusted))
    assert not np.any(none)


def test_a_planar_pair_resolved_to_the_wrong_pose_is_trusted_by_its_other() -> None:
    # On a planar strip the other pairs resolve every planar pair; one pair
    # resolved to the wrong candidate, 23 degrees off, is dropped by rotation
    # averaging, and its other candidate, which agrees, makes it trusted.
    scene = SceneGenerator(
        image_count=12,
        point_count=400,
        camera_layout=CameraLayout.STRIP,
        point_layout=PointLayout.PLANE,
        neighbor_count=2,
    ).generate()
    graph = StructureFromMotionPipeline().correspondences(scene.images, StageTimer())
    pairs = list(graph.view_graph.pairs)
    # A pair in the middle of the strip, whose images have other pairs.
    index = next(
        index
        for index, pair in enumerate(pairs)
        if pair.first_image == 5 and pair.second_image == 6
    )
    assert pairs[index].geometry.is_ambiguous
    pair = pairs[index]
    geometry = pair.geometry
    pairs[index] = ImagePair(
        pair.first_image,
        pair.second_image,
        pair.matches,
        dataclasses.replace(
            geometry, selected_pose_index=1 - geometry.selected_pose_index
        ),
        pair.match_scores,
    )
    wrong = dataclasses.replace(graph, view_graph=ViewGraph(graph.image_count, pairs))
    motions = RelativeMotions.of(wrong, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    position = int(np.flatnonzero(np.equal(motions.pair_indices, index)).item(0))
    assert not estimate.is_motion_kept[position]
    is_trusted = AgreeingPairs(math.radians(10.0), 30).mask(wrong, motions, estimate)
    assert is_trusted[index]
    assert np.all(is_trusted)


def test_long_tracks_are_subsampled_across_the_images(
    graph: CorrespondenceGraph,
) -> None:
    motions = RelativeMotions.of(graph, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    is_supported = np.ones(graph.observations.count, dtype=np.bool_)
    positioned = TrackPositioner(max_track_length=4).position(
        state, estimate, is_supported
    )
    lengths = np.bincount(positioned.observation_points)
    full = np.diff(graph.observations.track_offsets)[positioned.point_tracks]
    np.testing.assert_array_equal(lengths, np.minimum(full, 4))
    images = graph.observations.image_indices[positioned.observations]
    shares = np.bincount(images, minlength=graph.image_count)
    assert np.min(shares) > 0.5 * np.mean(shares)
    assert np.all(positioned.positions.is_camera_determined)
    # A subset that kept the same images for every point, or every other image,
    # once split the cameras into rigid components that share no points.
    np.testing.assert_array_equal(positioned.positions.camera_component_indices, 0)
    point_images = np.zeros((len(positioned.point_tracks), graph.image_count), bool)
    point_images[positioned.observation_points, images] = True
    together = point_images.T.astype(np.int64) @ point_images.astype(np.int64)
    assert np.all(together[~np.eye(graph.image_count, dtype=bool)] > 0)


def test_rotation_angles_are_measured() -> None:
    angle = 0.3
    turn = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ]
    )
    assert math.isclose(AgreeingPairs.angle(turn, np.eye(3)), angle, rel_tol=1e-12)


def test_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="max angle error"):
        _ = TrackPositioner(max_angle_error=0.0)
    with pytest.raises(ValueError, match="max track length"):
        _ = TrackPositioner(max_track_length=1)
    with pytest.raises(ValueError, match="round count"):
        _ = GlobalRefiner(
            ModelAdjuster(), TrackTriangulator(), FilterParameters(), 0, 1, 10.0, 1e-3
        )
    with pytest.raises(ValueError, match="stable change ratio"):
        _ = GlobalRefiner(
            ModelAdjuster(), TrackTriangulator(), FilterParameters(), 3, 1, 10.0, 0.0
        )
    with pytest.raises(ValueError, match="minimum model size"):
        _ = GlobalMapperParameters(minimum_model_size=1)
    with pytest.raises(ValueError, match="max rotation error"):
        _ = GlobalMapperParameters(max_rotation_error=-1.0)
