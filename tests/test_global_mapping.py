from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
import pytest
from array_type import BoolArray, Float64Array, IntegerArray
from multi_view_geometry import (
    GlobalPositioningParameters,
    GlobalPositions,
    RandomPositionInitializer,
    RotationAveragingParameters,
)
from view_graph import (
    ImagePair,
    InconsistentTrackPolicy,
    TrackBuilder,
    ViewGraph,
)

from structure_from_motion import (
    AgreeingPairSelector,
    ConsistentMatchFilter,
    CorrespondenceGraph,
    CorrespondenceParameters,
    FilterParameters,
    GlobalMapper,
    GlobalMapperParameters,
    GlobalRefiner,
    GlobalRetriangulator,
    GlobalRotationEstimator,
    ImageFeatures,
    IncrementalMapperParameters,
    MapperMethod,
    MappingStage,
    MatchedImages,
    ModelAdjuster,
    ModelState,
    ObservationFilter,
    PositionedTracks,
    RelativeMotions,
    RotationEstimate,
    ScaleConsistentComponentSplitter,
    StageTimer,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    TrackPositioner,
    TrackTriangulator,
    ViewGraphCalibrator,
)

from .accuracy import Accuracy
from .camera_layout import CameraLayout
from .conftest import true_state
from .point_layout import PointLayout
from .pose_consistency import PoseConsistency
from .ring_scene import RingScene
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
    accuracy = Accuracy.from_model(model, scene)
    assert accuracy.max_rotation_error_degrees < scenario.max_rotation_error_degrees
    assert accuracy.max_center_error < scenario.max_center_error
    assert model.mean_reprojection_error < scenario.max_reprojection_error
    assert model.point_count > 0.5 * scenario.generator.point_count
    assert result.timings.get_seconds(MappingStage.ROTATION_AVERAGING) > 0.0
    assert result.timings.get_seconds(MappingStage.GLOBAL_POSITIONING) > 0.0
    assert result.timings.get_seconds(MappingStage.REGISTRATION) == 0.0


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
        accuracy = Accuracy.from_model(model, scene)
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


def test_a_random_positioning_start_draws_from_the_pipeline_seed() -> None:
    random_start = GlobalMapperParameters(
        positioning=GlobalPositioningParameters(initializer=RandomPositionInitializer())
    )
    mapper = random_start.build_mapper(7)
    assert isinstance(mapper, GlobalMapper)
    initializer = mapper.track_positioner.positioning.initializer
    assert isinstance(initializer, RandomPositionInitializer)
    assert initializer.seed == 7
    linear = GlobalMapperParameters()
    mapper = linear.build_mapper(7)
    assert isinstance(mapper, GlobalMapper)
    assert mapper.track_positioner.positioning is linear.positioning


def test_deviations_from_glomap_are_the_measured_ones() -> None:
    # Subsets of 25 observations position 20 times faster than GLOMAP's
    # whole tracks of up to 100 with the same errors; the floor keeps every
    # image positioned, which GLOMAP gets from whole tracks.
    parameters = GlobalMapperParameters()
    assert parameters.max_track_length == 25
    assert parameters.minimum_image_observation_count == 50
    assert parameters.filtering.max_error_pixels == 4.0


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
    assert parameters.minimum_inlier_ratio == 0.25
    assert parameters.max_angle_error == math.radians(1.0)
    assert parameters.uncalibrated_angle_factor == 2.0
    calibration = parameters.view_graph_calibration
    assert calibration is not None
    assert calibration.minimum_inlier_count == 30
    assert calibration.calibrator.loss_scale == 1e-2
    # MultiViewGeometry stops tighter than GLOMAP's 1e-5 and 100, which
    # stopped short of the focal length from starts far from it.
    assert calibration.calibrator.max_iterations == 1000
    assert calibration.calibrator.function_tolerance == 1e-8
    assert calibration.calibrator.max_change_ratio == 10.0
    assert calibration.calibrator.max_residual == 2.0
    assert parameters.filtering.minimum_triangulation_angle == math.radians(1.0)
    triangulation = parameters.triangulation
    assert triangulation.creation_max_error_pixels == 15.0
    assert triangulation.continuation_max_error_pixels == 15.0
    assert triangulation.retriangulation_max_error_pixels == 15.0
    assert triangulation.minimum_triangulation_angle == math.radians(1.0)
    assert parameters.adjustment_round_count == 3
    assert parameters.retriangulation_count == 1
    assert parameters.retriangulation_minimum_match_count == 15
    assert parameters.retriangulation_refinement_count == 5
    assert parameters.retriangulation_change_ratio == 0.0005
    assert parameters.initial_error_scale == 10.0
    assert parameters.stable_change_ratio == 0.001
    assert parameters.adjustment.global_adjuster.max_iterations == 200


def test_rotation_averaging_drops_a_wrong_motion(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    motions = RelativeMotions.from_graph(graph, 30)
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
    errors = [
        AgreeingPairSelector.angle(rotation, relative[0]) for rotation in relative
    ]
    assert math.degrees(max(errors)) < 0.1


def _turn(axis: int, degrees: float) -> Float64Array:
    angle = math.radians(degrees)
    first, second = [k for k in range(3) if k != axis]
    turn = np.eye(3)
    turn[first, first] = turn[second, second] = math.cos(angle)
    turn[first, second] = -math.sin(angle)
    turn[second, first] = math.sin(angle)
    return turn


def _star_with_wrong_weak_motions() -> tuple[RelativeMotions, list[Float64Array]]:
    # Five cameras joined by every exact motion with 100 inliers, and a sixth
    # joined to two of them exactly and to the other three by weak motions of 10
    # inliers that agree on a rotation 20 degrees off: more motions vote for the
    # wrong rotation of the sixth camera, but fewer inliers.
    angles = cast(
        list[float], np.random.default_rng(3).uniform(-40.0, 40.0, 6).tolist()
    )
    rotations = [_turn(k % 3, angle) for k, angle in enumerate(angles)]
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    pairs += [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5)]
    wrong = _turn(2, 20.0)
    relative = [rotations[j] @ np.transpose(rotations[i]) for i, j in pairs]
    for k in (-3, -2, -1):
        relative[k] = wrong @ rotations[5] @ np.transpose(rotations[pairs[k][0]])
    counts = np.full(len(pairs), 100)
    counts[-3:] = 10
    motions = RelativeMotions(
        pair_indices=np.arange(len(pairs)),
        pairs=np.array(pairs),
        rotations=np.stack(relative),
        translations=np.zeros((len(pairs), 3)),
        is_translation_determined=np.zeros(len(pairs), dtype=np.bool_),
        inlier_counts=counts,
    )
    return (motions, rotations)


@pytest.mark.parametrize(("is_weighted", "is_right"), [(True, True), (False, False)])
def test_weighted_rotation_averaging_trusts_the_motions_with_more_inliers(
    is_weighted: bool, is_right: bool
) -> None:
    motions, rotations = _star_with_wrong_weak_motions()
    estimate = GlobalRotationEstimator(is_weighted=is_weighted).estimate(motions, 6)
    estimated = cast(list[Float64Array], list(estimate.rotations))
    error = AgreeingPairSelector.angle(
        estimated[5] @ np.transpose(estimated[0]),
        rotations[5] @ np.transpose(rotations[0]),
    )
    assert (math.degrees(error) < 1.0) is is_right


def test_only_the_estimator_supplies_the_rotation_weights() -> None:
    with pytest.raises(ValueError, match="is_weighted"):
        _ = GlobalRotationEstimator(
            averaging=RotationAveragingParameters(is_weighted=True)
        )


def test_the_tracks_are_joined_anew_from_the_trusted_pairs(
    graph: CorrespondenceGraph,
) -> None:
    motions = RelativeMotions.from_graph(graph, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    is_trusted = AgreeingPairSelector(math.radians(10.0), 30).mask(
        graph, motions, estimate
    )
    assert np.all(is_trusted)
    same = graph.restricted(is_trusted)
    assert same.tracks.track_count == graph.tracks.track_count
    np.testing.assert_array_equal(
        same.observations.track_offsets, graph.observations.track_offsets
    )
    assert graph.restricted(np.zeros_like(is_trusted)).tracks.track_count == 0
    # Without the pairs of image 0 its keypoints join no track.
    pairs = graph.view_graph.image_pairs
    is_kept = np.all(np.not_equal(pairs, 0), axis=1)
    without = graph.restricted(is_kept)
    assert without.view_graph.pair_count == int(np.count_nonzero(is_kept))
    assert not np.any(np.equal(without.observations.image_indices, 0))
    assert without.track_builder is graph.track_builder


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
    motions = RelativeMotions.from_graph(wrong, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    position = int(np.flatnonzero(np.equal(motions.pair_indices, index)).item(0))
    assert not estimate.is_motion_kept[position]
    is_trusted = AgreeingPairSelector(math.radians(10.0), 30).mask(
        wrong, motions, estimate
    )
    assert is_trusted[index]
    assert np.all(is_trusted)


def test_a_wrong_pair_across_a_symmetric_scene_fuses_no_tracks() -> None:
    # One pair matches the twins of a half-turn symmetric scene: verified,
    # consistent, and dropped by rotation averaging. Tracks kept from every
    # verified pair fused 1217 of 1795 tracks across the two sides, and the
    # model stayed 0.05 degrees off (1.7 with three wrong pairs). Joined anew
    # from the trusted pairs they reach the 0.03 degrees of the scene without
    # the wrong pair, and the re-triangulation from every verified pair keeps
    # 3 of its 1521 matches, which happen to agree with the model.
    scene = RingScene(
        track_lengths=None, point_count=1500, wrong_pair_step=30
    ).generate()
    result = StructureFromMotionPipeline(GLOBAL).reconstruct(scene.images)
    assert result.registration_ratio == 1.0
    model = result.models[0]
    accuracy = Accuracy.from_model(model, scene)
    assert accuracy.max_rotation_error_degrees < 0.04
    assert accuracy.max_center_error < 1e-3
    graph = result.correspondence_graph
    wrong = [
        pair.match_count
        for pair in graph.view_graph.pairs
        if pair.second_image - pair.first_image == 30
    ]
    assert sum(wrong) < 0.01 * 1500
    # The model's points index the returned graph, whose tracks, but for a
    # few joined by wrong matches, each see one true point.
    table = graph.observations
    owners = np.concatenate(scene.keypoint_points)[
        graph.keypoints.offsets[table.image_indices] + table.keypoint_indices
    ]
    offsets = cast(list[int], table.track_offsets.tolist())
    mixed = 0
    for track in cast(list[int], model.point_tracks.tolist()):
        seen = owners[offsets[track] : offsets[track + 1]]
        mixed += len(set(cast(list[int], seen[seen >= 0].tolist()))) > 1
    assert mixed < 0.01 * model.point_count


def test_models_without_retriangulation_index_the_returned_graph() -> None:
    # Without a round, the models keep the graph of the trusted pairs, whose
    # tracks differ from those of every pair once a wrong pair is dropped.
    scene = RingScene(
        image_count=30, track_lengths=None, point_count=400, wrong_pair_step=15
    ).generate()
    parameters = StructureFromMotionParameters(
        mapper=GlobalMapperParameters(retriangulation_count=0)
    )
    result = StructureFromMotionPipeline(parameters).reconstruct(scene.images)
    model = result.models[0]
    graph = result.correspondence_graph
    images = model.image_indices[model.observation_images]
    observations = graph.observations.row_observations[
        graph.keypoints.rows(images, model.observation_keypoints)
    ]
    assert np.all(observations >= 0)
    assert np.array_equal(
        graph.observations.track_indices[observations],
        model.point_tracks[model.observation_points],
    )


def _with_an_image_turned_in_place(scene: SyntheticScene) -> SyntheticScene:
    # A copy of image 3 at the same center, turned by 6 degrees and matched with it.
    images = scene.images
    intrinsic = images.intrinsics[0]
    source = images.images[3]
    turn = _turn(1, 6.0)
    rays = np.asarray(intrinsic.unproject(source.keypoints).directions) @ turn.T
    pixels = np.asarray(intrinsic.project(rays).pixels, dtype=np.float64)
    pixels += np.random.default_rng(0).normal(0.0, 0.5, pixels.shape)
    turned = len(images.images)
    identity = np.stack([np.arange(len(pixels))] * 2, axis=1)
    return dataclasses.replace(
        scene,
        images=MatchedImages(
            intrinsics=images.intrinsics,
            images=[*images.images, ImageFeatures(0, pixels)],
            matches=ViewGraph(
                turned + 1,
                [*images.matches.pairs, ImagePair(3, turned, identity, None)],
            ),
        ),
        rotations=np.concatenate([scene.rotations, turn @ scene.rotations[[3]]]),
        translations=np.concatenate(
            [scene.translations, scene.translations[[3]] @ turn.T]
        ),
    )


def test_an_image_turned_in_place_keeps_its_matches(
    scene: SyntheticScene,
) -> None:
    # The rays of a pure rotation meet nowhere, or behind the cameras under the
    # noise, but the points that other images determine confirm the matches.
    turned_scene = _with_an_image_turned_in_place(scene)
    turned = turned_scene.images.image_count - 1
    result = StructureFromMotionPipeline(GLOBAL).reconstruct(turned_scene.images)
    assert result.registration_ratio == 1.0
    model = result.models[0]
    counts = np.bincount(model.image_indices[model.observation_images])
    assert counts[turned] > 0.95 * counts[3]


def test_a_match_without_intersecting_rays_needs_a_point_that_uses_both_keypoints(
    scene: SyntheticScene,
) -> None:
    turned_scene = _with_an_image_turned_in_place(scene)
    image_count = turned_scene.images.image_count
    turned = image_count - 1
    graph = StructureFromMotionPipeline().correspondences(
        turned_scene.images, StageTimer()
    )
    # The turned camera moves by a thousandth of a unit to the right, and the wrong
    # matches by 8 pixels to the right, so that their rays meet behind the cameras.
    # The points of the model reproject within the 15 pixels of the filter, but do
    # not use the moved keypoints. No point confirms the right matches that no
    # third image sees.
    pair = graph.view_graph.pair(3, turned)
    is_moved = np.arange(pair.match_count) < 50
    pixels = graph.keypoints.pixels.copy()
    rows = cast(IntegerArray, graph.keypoints.offsets[turned] + pair.matches[:, 1])
    pixels[rows[is_moved], 0] += 8.0
    moved = dataclasses.replace(
        graph, keypoints=dataclasses.replace(graph.keypoints, pixels=pixels)
    )
    translations = turned_scene.translations.copy()
    translations[turned, 0] -= 1e-3
    shifted_scene = dataclasses.replace(turned_scene, translations=translations)
    state = true_state(shifted_scene, moved, list(range(image_count)))
    _ = TrackTriangulator().create_points(
        state, np.arange(moved.observations.track_count), 4.0
    )
    kept = ConsistentMatchFilter().view_graph(moved, [state]).pair(3, turned)
    is_kept = np.isin(pair.matches[:, 1], kept.matches[:, 1])
    assert np.count_nonzero(is_kept[is_moved]) == 0
    assert np.mean(is_kept[~is_moved]) > 0.9


def test_tracks_seen_twice_in_an_image_are_mapped(scene: SyntheticScene) -> None:
    parameters = dataclasses.replace(
        GLOBAL,
        correspondence=CorrespondenceParameters(
            track_builder=TrackBuilder(
                inconsistency_policy=InconsistentTrackPolicy.KEEP
            )
        ),
    )
    result = StructureFromMotionPipeline(parameters).reconstruct(scene.images)
    assert result.registration_ratio == 1.0
    assert Accuracy.from_model(result.models[0], scene).max_rotation_error_degrees < 0.1


def test_a_loop_cut_by_rotation_averaging_closes_again() -> None:
    # A focal length of 560 pixels given as known for a true 700 biases every
    # relative rotation, so the ring misses closure by 74 degrees and L1
    # averaging drops the ten pairs of one cut. Tracks joined only from the
    # trusted pairs left the ring open and the cameras by the cut 0.26 degrees
    # off; re-triangulated from every verified pair, as GLOMAP's step 7 does,
    # the loop closes with the focal length refined, as from all pairs at once
    # (0.121 degrees).
    scene = RingScene(given_focal_length=560.0).generate()
    result = StructureFromMotionPipeline(GLOBAL).reconstruct(scene.images)
    assert result.registration_ratio == 1.0
    model = result.models[0]
    accuracy = Accuracy.from_model(model, scene)
    assert accuracy.max_rotation_error_degrees < 0.13
    focal_length = float(np.asarray(model.intrinsics[0].camera_model.fx))
    assert abs(focal_length - 700.0) < 1.0
    graph = result.correspondence_graph
    assert graph.view_graph.pair_count == 60 * 4


@pytest.mark.parametrize("given_focal_length", [805.0, 840.0])
def test_view_graph_calibration_corrects_a_wrong_focal_length(
    given_focal_length: float,
) -> None:
    # Short tracks and a focal length 15 or 20 percent too long, marked as not
    # known: the calibration brings it within 1 percent of the true 700
    # pixels before rotation averaging, and the relative poses estimated anew
    # with it agree with the final model, which a model bent by the wrong
    # focal length would not.
    scene = RingScene(given_focal_length=given_focal_length).generate()
    images = dataclasses.replace(scene.images, is_focal_length_known=[False])
    graph = StructureFromMotionPipeline().correspondences(images, StageTimer())
    calibrated = ViewGraphCalibrator().calibrate(graph)
    focal = float(np.asarray(calibrated.intrinsics[0].camera_model.fx))
    assert abs(focal - 700.0) < 7.0
    result = StructureFromMotionPipeline(GLOBAL).reconstruct(images)
    assert result.registration_ratio == 1.0
    model = result.models[0]
    assert Accuracy.from_model(model, scene).max_rotation_error_degrees < 0.2
    angles = PoseConsistency.angles(model, result.correspondence_graph)
    assert np.median(angles) < 0.2
    assert np.percentile(angles, 95) < 0.5


def test_known_and_undetermined_focal_lengths_are_kept(
    graph: CorrespondenceGraph,
) -> None:
    # Known focal lengths, the default, leave the graph as it is; so do
    # cameras that all fixate one center, whose pairs do not determine theirs.
    assert ViewGraphCalibrator().calibrate(graph) is graph
    scene = RingScene(track_lengths=None, point_count=1500).generate()
    images = dataclasses.replace(scene.images, is_focal_length_known=[False])
    fixating = StructureFromMotionPipeline().correspondences(images, StageTimer())
    assert ViewGraphCalibrator().calibrate(fixating) is fixating


def test_models_start_from_the_observations_within_the_angle(
    graph: CorrespondenceGraph,
) -> None:
    # A camera whose focal length is not known accepts twice the angle, as in
    # GLOMAP's FilterTracksByAngle.
    motions = RelativeMotions.from_graph(graph, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    unknown = dataclasses.replace(graph, is_focal_length_known=np.array([False]))
    images = np.arange(graph.image_count)
    used: list[BoolArray] = []
    for current, angle in ((graph, 2e-4), (unknown, 1e-4), (graph, 1e-4)):
        state = ModelState(current, np.ones(graph.image_count, dtype=np.bool_))
        positioner = TrackPositioner(max_angle_error=angle)
        positioned = positioner.position(state, estimate)
        positioner.seed(state, positioned, estimate, images)
        used.append(state.is_used.copy())
        angles = positioned.positions.observation_residual_angles
        is_used = state.is_used[positioned.observations]
        assert np.all(np.less_equal(angles[is_used], 2e-4))
    np.testing.assert_array_equal(used[0], used[1])
    assert np.count_nonzero(used[2]) < np.count_nonzero(used[1])


def test_long_tracks_are_subsampled_across_the_images(
    graph: CorrespondenceGraph,
) -> None:
    motions = RelativeMotions.from_graph(graph, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    positioner = TrackPositioner(max_track_length=4, minimum_image_observation_count=0)
    positioned = positioner.position(state, estimate)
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


@pytest.mark.parametrize("floor", [0, 60])
def test_every_image_keeps_its_floor_of_observations(
    graph: CorrespondenceGraph, floor: int
) -> None:
    # Two of 16 observations per point leave each image 50 in expectation and
    # some fewer than 60; the floor lifts every image to 60, and every point
    # keeps at least two.
    motions = RelativeMotions.from_graph(graph, 30)
    estimate = GlobalRotationEstimator().estimate(motions, graph.image_count)
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    positioner = TrackPositioner(
        max_track_length=2, minimum_image_observation_count=floor
    )
    positioned = positioner.position(state, estimate)
    images = graph.observations.image_indices[positioned.observations]
    shares = np.bincount(images, minlength=graph.image_count)
    lengths = np.bincount(positioned.observation_points)
    assert np.all(lengths >= 2)
    if floor == 0:
        np.testing.assert_array_equal(lengths, 2)
        assert np.min(shares) < 60
    else:
        assert np.min(shares) >= 60
        assert np.sum(shares) < 60 * graph.image_count + 2 * len(lengths)


def test_pairs_below_the_inlier_ratio_give_no_motion(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    # Verification records the distinct putative matches of each pair, from
    # which GLOMAP's inlier ratio is taken.
    for putative, verified in zip(
        scene.images.matches.pairs, graph.view_graph.pairs, strict=True
    ):
        distinct = len(np.unique(putative.matches, axis=0))
        assert verified.geometry.match_count == distinct
        assert verified.geometry.inlier_ratio == verified.match_count / distinct
    ratios = [pair.geometry.inlier_ratio for pair in graph.view_graph.pairs]
    threshold = float(np.median(ratios))
    every = RelativeMotions.from_graph(graph, 30)
    kept = RelativeMotions.from_graph(graph, 30, threshold)
    assert 0 < kept.count < every.count
    for index in cast(list[int], kept.pair_indices.tolist()):
        assert ratios[index] >= threshold


def test_rotation_angles_are_measured() -> None:
    angle = 0.3
    turn = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle), -math.sin(angle)],
            [0.0, math.sin(angle), math.cos(angle)],
        ]
    )
    assert math.isclose(
        AgreeingPairSelector.angle(turn, np.eye(3)), angle, rel_tol=1e-12
    )


@dataclass(frozen=True)
class _SplittingPositioner(TrackPositioner):
    """A positioner that splits the cameras into two rigid components at ``split``."""

    split: int = 8

    @override
    def position(
        self, state: ModelState, estimate: RotationEstimate
    ) -> PositionedTracks:
        positioned = super().position(state, estimate)
        image_count = state.graph.image_count
        labels = np.greater_equal(np.arange(image_count), self.split).astype(np.int64)
        positions = dataclasses.replace(
            positioned.positions, camera_component_indices=labels
        )
        return dataclasses.replace(positioned, positions=positions)


def test_each_rigid_component_of_one_rotation_component_starts_a_model(
    graph: CorrespondenceGraph,
) -> None:
    # Rotations that one component holds together while the positions fall
    # apart into two rigid components give a model for each.
    estimate = GlobalRotationEstimator().estimate(
        RelativeMotions.from_graph(graph, 30), graph.image_count
    )
    assert estimate.component_count == 1
    mapper = GlobalMapperParameters(minimum_model_size=3).build_mapper()
    assert isinstance(mapper, GlobalMapper)
    splitting = dataclasses.replace(mapper, track_positioner=_SplittingPositioner())
    mapped = splitting.reconstruct(graph, StageTimer())
    images = sorted(
        cast(list[int], model.image_indices.tolist()) for model in mapped.models
    )
    assert images == [list(range(8)), list(range(8, 16))]


def _collapsed_positions() -> tuple[PositionedTracks, IntegerArray]:
    """
    One rigid component whose four first cameras shrank to a thousandth of its size.

    Each group sees ten points of its own at the depths of its cameras, and
    the last shrunk camera sees five more with the others, far beyond its
    other depths but at depths of the others; every ray agrees.
    """
    generator = np.random.default_rng(7)
    shrunk = 1e-3 * generator.normal(size=(4, 3))
    full = np.array([[3.0, 0.0, 0.0], [3.0, 1.0, 0.0]])
    centers = np.concatenate((shrunk, full))
    shrunk_points = 5e-3 * generator.normal(size=(10, 3))
    full_points = full.mean(axis=0) + generator.normal(size=(10, 3))
    far_points = np.array([0.0, 50.0, 0.0]) + generator.normal(size=(5, 3))
    points = np.concatenate((shrunk_points, full_points, far_points))
    images = np.concatenate(
        (np.repeat(np.arange(4), 10), np.repeat([4, 5], 10), np.repeat([3, 4, 5], 5))
    )
    observation_points = np.concatenate(
        (
            np.tile(np.arange(10), 4),
            np.tile(np.arange(10, 20), 2),
            np.tile(np.arange(20, 25), 3),
        )
    )
    observation_count = len(images)
    positions = GlobalPositions(
        centers=centers,
        points=points,
        is_camera_determined=np.ones(6, dtype=np.bool_),
        is_point_determined=np.ones(25, dtype=np.bool_),
        camera_component_indices=np.zeros(6, dtype=np.int64),
        is_rigidity_checked=True,
        observation_residual_angles=np.zeros(observation_count),
        observation_scales=np.ones(observation_count),
        direction_residual_angles=np.empty(0),
        direction_scales=np.empty(0),
        cost=0.0,
        iterations=1,
        is_converged=True,
    )
    positioned = PositionedTracks(
        positions=positions,
        observations=np.arange(observation_count),
        observation_points=observation_points,
        point_tracks=np.arange(25),
    )
    return positioned, images


@pytest.mark.parametrize(
    ("max_depth_ratio", "expected"),
    [(100.0, [[0, 1, 2, 3], [4, 5]]), (math.inf, [[0, 1, 2, 3, 4, 5]])],
)
def test_points_at_inconsistent_depths_hold_no_component_together(
    max_depth_ratio: float, expected: list[list[int]]
) -> None:
    # In ETH3D's meadow, positioning shrank the cameras whose rotations agreed
    # while two cameras 6 degrees off kept their size, held by far points.
    positioned, images = _collapsed_positions()
    components = ScaleConsistentComponentSplitter(
        max_depth_ratio=max_depth_ratio
    ).component_images(positioned, images, np.ones(len(images), dtype=np.bool_), 2)
    assert [cast(list[int], c.tolist()) for c in components] == expected


def test_too_few_shared_points_link_no_images() -> None:
    positioned, images = _collapsed_positions()
    is_agreeing = np.ones(len(images), dtype=np.bool_)
    components = ScaleConsistentComponentSplitter(
        minimum_shared_point_count=16
    ).component_images(positioned, images, is_agreeing, 1)
    assert [len(c) for c in components] == [1] * 6
    # Observations that disagree link nothing either.
    is_agreeing[images >= 4] = False
    components = ScaleConsistentComponentSplitter().component_images(
        positioned, images, is_agreeing, 2
    )
    assert [cast(list[int], c.tolist()) for c in components] == [[0, 1, 2, 3]]


@dataclass(frozen=True)
class _SpoilingAdjuster(ModelAdjuster):
    """An adjuster that moves nothing but spoils ``tracks`` on its first call."""

    tracks: tuple[int, ...] = ()
    point_counts: list[int] = field(default_factory=list)

    @override
    def adjust_global(self, state: ModelState) -> None:
        if not self.point_counts:
            state.set_points(
                np.array(self.tracks, dtype=np.int64),
                np.full((len(self.tracks), 3), np.nan),
            )
        self.point_counts.append(state.point_count)


@pytest.mark.parametrize(("spoiled", "adjustment_count"), [(0, 1), (1, 1), (2, 2)])
def test_the_refiner_adjusts_again_while_the_filters_change_tracks(
    scene: SyntheticScene,
    graph: CorrespondenceGraph,
    spoiled: int,
    adjustment_count: int,
) -> None:
    # GLOMAP counts the tracks a filter changes: a spoiled point loses every
    # observation but counts once, so one is within 1.5 tracks and two are not.
    state = true_state(scene, graph, list(range(graph.image_count)))
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    filtering = FilterParameters()
    _ = ObservationFilter(filtering).filter(state)
    tracks = np.flatnonzero(state.is_triangulated)[:spoiled]
    adjuster = _SpoilingAdjuster(tracks=tuple(cast(list[int], tracks.tolist())))
    refiner = GlobalRefiner(
        adjuster=adjuster,
        filtering=filtering,
        round_count=3,
        initial_error_scale=10.0,
        stable_change_ratio=1.5 / state.point_count,
    )
    refiner.refine(state, StageTimer())
    assert len(adjuster.point_counts) == adjustment_count
    assert np.all(~state.is_triangulated[tracks])


def test_settings_are_validated() -> None:
    with pytest.raises(ValueError, match="max angle error"):
        _ = TrackPositioner(max_angle_error=0.0)
    with pytest.raises(ValueError, match="max track length"):
        _ = TrackPositioner(max_track_length=1)
    with pytest.raises(ValueError, match="minimum image observation count"):
        _ = TrackPositioner(minimum_image_observation_count=-1)
    with pytest.raises(ValueError, match="uncalibrated angle factor"):
        _ = TrackPositioner(uncalibrated_angle_factor=0.5)
    with pytest.raises(ValueError, match="minimum inlier count"):
        _ = ViewGraphCalibrator(minimum_inlier_count=7)
    with pytest.raises(ValueError, match="round count"):
        _ = GlobalRefiner(ModelAdjuster(), FilterParameters(), 0, 10.0, 1e-3)
    with pytest.raises(ValueError, match="stable change ratio"):
        _ = GlobalRefiner(ModelAdjuster(), FilterParameters(), 3, 10.0, 0.0)
    with pytest.raises(ValueError, match="max error pixels"):
        _ = ConsistentMatchFilter(max_error_pixels=0.0)
    with pytest.raises(ValueError, match="minimum match count"):
        _ = ConsistentMatchFilter(minimum_match_count=-1)
    with pytest.raises(ValueError, match="refinement count"):
        _ = GlobalRetriangulator(
            ModelAdjuster(),
            TrackTriangulator(),
            FilterParameters(),
            refinement_count=-1,
        )
    with pytest.raises(ValueError, match="refinement change ratio"):
        _ = GlobalRetriangulator(
            ModelAdjuster(),
            TrackTriangulator(),
            FilterParameters(),
            refinement_change_ratio=0.0,
        )
    for ratio in (0.5, math.nan):
        with pytest.raises(ValueError, match="max depth ratio"):
            _ = ScaleConsistentComponentSplitter(max_depth_ratio=ratio)
    with pytest.raises(ValueError, match="minimum shared point count"):
        _ = GlobalMapperParameters(minimum_shared_point_count=0)
    with pytest.raises(ValueError, match="minimum inlier ratio"):
        _ = GlobalMapperParameters(minimum_inlier_ratio=1.5)
    with pytest.raises(ValueError, match="minimum model size"):
        _ = GlobalMapperParameters(minimum_model_size=1)
    with pytest.raises(ValueError, match="max rotation error"):
        _ = GlobalMapperParameters(max_rotation_error=-1.0)
