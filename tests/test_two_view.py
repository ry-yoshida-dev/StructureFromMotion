from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from array_type import Float64Array
from multi_view_geometry import (
    EightPointRelativePoseSolver,
    FivePointRelativePoseSolver,
)
from sample_consensus import ConsensusResult, IndexArray, SACRunner

from structure_from_motion import (
    CorrespondenceGraph,
    PlanarAmbiguityResolver,
    PlanarResolutionMethod,
    PlaneNormalPlanarConsistencyScorer,
    RelativePoseMethod,
    StageTimer,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    TwoViewConfiguration,
    TwoViewEstimator,
    TwoViewParameters,
)

from .camera_layout import CameraLayout
from .point_layout import PointLayout
from .scene_generator import SceneGenerator
from .synthetic_scene import SyntheticScene

_THRESHOLD = 4.0 / 700.0


def _rays(
    generator: np.random.Generator, rotation: np.ndarray, center: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    points = generator.uniform([-3.0, -3.0, 6.0], [3.0, 3.0, 12.0], (count, 3))
    first = points / np.linalg.norm(points, axis=1, keepdims=True)
    second = (points - center) @ rotation.T
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    return (first, second)


def _rotation(angle: float) -> np.ndarray:
    cosine, sine = math.cos(angle), math.sin(angle)
    return np.array([[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]])


@pytest.mark.parametrize("method", list(RelativePoseMethod))
def test_verify_recovers_pose_and_rejects_outliers(method: RelativePoseMethod) -> None:
    generator = np.random.default_rng(0)
    rotation = _rotation(0.1)
    center = np.array([2.0, 0.3, 0.0])
    first, second = _rays(generator, rotation, center, 200)
    second[:40] = generator.normal(size=(40, 3))
    second[:40] /= np.linalg.norm(second[:40], axis=1, keepdims=True)
    estimator = TwoViewEstimator(TwoViewParameters(method=method))
    geometry, inliers = estimator.verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.CALIBRATED
    assert geometry.pose is not None
    # A wrong match that happens to lie within the threshold keeps a small weight.
    np.testing.assert_allclose(geometry.pose.rotation_matrix, rotation, atol=2e-3)
    np.testing.assert_allclose(
        geometry.pose.center, center / np.linalg.norm(center), atol=1e-2
    )
    assert np.count_nonzero(inliers < 40) <= 2
    assert geometry.inlier_count == len(inliers) >= 158
    assert geometry.median_triangulation_angle > math.radians(5.0)
    assert geometry.homography_inlier_ratio < 0.8
    assert not geometry.is_ambiguous


def test_verify_detects_pure_rotation() -> None:
    generator = np.random.default_rng(1)
    first, second = _rays(generator, _rotation(0.2), np.zeros(3), 150)
    second += generator.normal(0.0, 0.3 / 700.0, second.shape)
    estimator = TwoViewEstimator()
    geometry, inliers = estimator.verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.PANORAMIC
    assert geometry.configuration.is_verified
    assert not geometry.configuration.is_translation_determined
    assert geometry.homography_inlier_ratio > 0.8
    assert geometry.baseline_ratio < 0.5 * _THRESHOLD
    assert geometry.pose is not None
    np.testing.assert_allclose(geometry.pose.rotation_matrix, _rotation(0.2), atol=1e-3)
    assert len(inliers) == geometry.inlier_count


def _plane_rays(
    generator: np.random.Generator, rotation: np.ndarray, center: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray]:
    # Points on the ground plane y = 1.5 ahead of the first camera.
    points = np.stack(
        [
            generator.uniform(-4.0, 4.0, count),
            np.full(count, 1.5),
            generator.uniform(4.0, 12.0, count),
        ],
        axis=1,
    )
    first = points / np.linalg.norm(points, axis=1, keepdims=True)
    second = (points - center) @ rotation.T
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    return (first, second)


def test_verify_decomposes_planar_pairs() -> None:
    generator = np.random.default_rng(3)
    rotation = _rotation(0.05)
    center = np.array([0.2, 0.0, 1.0])
    first, second = _plane_rays(generator, rotation, center, 200)
    second += generator.normal(0.0, 0.5 / 700.0, second.shape)
    geometry, inliers = TwoViewEstimator().verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.PLANAR
    assert geometry.configuration.is_translation_determined
    assert len(inliers) == geometry.inlier_count >= 190
    assert geometry.homography_inlier_ratio > 0.8
    assert 1 <= len(geometry.candidate_poses) <= 2
    errors = [
        np.max(np.abs(pose.rotation_matrix - rotation))
        + np.max(np.abs(pose.center - center / np.linalg.norm(center)))
        for pose in geometry.candidate_poses
    ]
    assert min(errors) < 2e-2
    assert all(angle > 0.0 for angle in geometry.candidate_triangulation_angles)
    assert geometry.is_planar
    assert geometry.candidate_normals.shape == (len(geometry.candidate_poses), 3)
    np.testing.assert_allclose(np.linalg.norm(geometry.candidate_normals, axis=1), 1.0)


def test_planar_pairs_keep_the_matches_off_the_plane() -> None:
    # As COLMAP keeps the larger inlier set of its models, a planar pair keeps
    # the matches off the plane that the essential matrix explains, while its
    # poses and inlier count stay those of the homography.
    generator = np.random.default_rng(4)
    rotation = _rotation(0.05)
    center = np.array([0.2, 0.0, 1.0])
    plane_first, plane_second = _plane_rays(generator, rotation, center, 180)
    off_first, off_second = _rays(generator, rotation, center, 20)
    first = np.concatenate((plane_first, off_first))
    second = np.concatenate((plane_second, off_second))
    second += generator.normal(0.0, 0.3 / 700.0, second.shape)
    geometry, inliers = TwoViewEstimator().verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.PLANAR
    assert geometry.inlier_count <= 185
    assert np.count_nonzero(inliers >= 180) >= 18
    assert len(inliers) >= 195


def test_verify_marks_too_few_matches_degenerate() -> None:
    generator = np.random.default_rng(2)
    first, second = _rays(generator, np.eye(3), np.array([1.0, 0.0, 0.0]), 10)
    estimator = TwoViewEstimator()
    geometry, inliers = estimator.verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.DEGENERATE
    assert not geometry.configuration.is_verified
    assert geometry.pose is None
    assert len(inliers) == 0


def test_verify_keeps_noisy_pairs_at_the_minimum_inlier_count() -> None:
    # Fifteen correct matches with a pixel of noise are the minimum: a model
    # from one sample often misses some of them, so one sample is not enough.
    generator = np.random.default_rng(0)
    counts: list[int] = []
    for _ in range(40):
        first, second = _rays(generator, _rotation(0.3), np.array([2.0, 0.3, 0.0]), 15)
        first += generator.normal(0.0, 1.0 / 700.0, first.shape)
        second += generator.normal(0.0, 1.0 / 700.0, second.shape)
        first /= np.linalg.norm(first, axis=1, keepdims=True)
        second /= np.linalg.norm(second, axis=1, keepdims=True)
        _, inliers = TwoViewEstimator().verify(first, second, _THRESHOLD, None)
        counts.append(len(inliers))
    # One pair misses the minimum however many samples are drawn.
    assert counts.count(15) >= 39


def test_verify_stops_sampling_once_the_minimum_inlier_count_would_be_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Unrelated rays support no geometry. A model with the 15 inliers that keep a
    # pair among these 30 matches would be drawn within 432 five-point samples at
    # the confidence of 0.9999, so neither run needs the 10,000 of its cap.
    generator = np.random.default_rng(5)
    first = generator.normal(size=(30, 3))
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = generator.normal(size=(30, 3))
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    iterations: list[int] = []
    try_run = SACRunner[object, object].try_run

    def recording_try_run(
        runner: SACRunner[object, object],
        data: object,
        ordering: IndexArray | None = None,
    ) -> ConsensusResult[object] | None:
        result = try_run(runner, data, ordering)
        if result is not None:
            iterations.append(result.iteration_count)
        return result

    monkeypatch.setattr(SACRunner, "try_run", recording_try_run)
    geometry, inliers = TwoViewEstimator().verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.DEGENERATE
    assert len(inliers) == 0
    assert len(iterations) == 2
    assert iterations[0] <= 432 + 64
    assert max(iterations) < 1000


def test_estimate_keeps_only_true_matches(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    wrong = 0
    total = 0
    for pair in graph.view_graph.pairs:
        first = scene.keypoint_points[pair.first_image][pair.matches[:, 0]]
        second = scene.keypoint_points[pair.second_image][pair.matches[:, 1]]
        wrong += int(np.count_nonzero(np.not_equal(first, second) | np.less(first, 0)))
        total += pair.match_count
        assert pair.match_scores is not None
        assert pair.geometry.inlier_count == pair.match_count
    assert total > 10_000
    assert wrong < 0.01 * total


def _resolved_graph(
    generator: SceneGenerator, method: PlanarResolutionMethod
) -> tuple[SyntheticScene, CorrespondenceGraph]:
    scene = generator.generate()
    parameters = StructureFromMotionParameters(
        two_view=TwoViewParameters(
            ambiguity_resolver=PlanarAmbiguityResolver(method=method)
        )
    )
    graph = StructureFromMotionPipeline(parameters).correspondences(
        scene.images, StageTimer()
    )
    return (scene, graph)


def _assert_planar_poses_true(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    planar = [
        pair
        for pair in graph.view_graph.pairs
        if pair.geometry.configuration is TwoViewConfiguration.PLANAR
    ]
    assert len(planar) >= 0.8 * graph.view_graph.pair_count
    assert sum(pair.geometry.is_ambiguous for pair in planar) > 0
    for pair in planar:
        assert pair.geometry.is_pose_resolved
        pose = pair.geometry.pose
        assert pose is not None
        true_relative = scene.rotations[[pair.second_image]] @ np.swapaxes(
            scene.rotations[[pair.first_image]], -1, -2
        )
        np.testing.assert_allclose(
            pose.rotation_matrix[np.newaxis], true_relative, atol=5e-3
        )


@pytest.mark.parametrize("method", list(PlanarResolutionMethod))
def test_planar_ambiguity_is_resolved_by_loops(method: PlanarResolutionMethod) -> None:
    # Four neighbors per image close triangles and share the plane: every method
    # has evidence.
    generator = SceneGenerator(
        image_count=12,
        point_count=300,
        camera_layout=CameraLayout.FORWARD_MOTION,
        point_layout=PointLayout.PLANE,
    )
    _assert_planar_poses_true(*_resolved_graph(generator, method))


@pytest.mark.parametrize(
    "camera_layout", [CameraLayout.FORWARD_MOTION, CameraLayout.STRIP]
)
@pytest.mark.parametrize(
    "method",
    [PlanarResolutionMethod.LOOPS_AND_NORMALS, PlanarResolutionMethod.PLANE_NORMALS],
)
def test_planar_chain_is_resolved_by_plane_normals(
    camera_layout: CameraLayout, method: PlanarResolutionMethod
) -> None:
    # A chain closes no loop; the next pair sees the same plane.
    generator = SceneGenerator(
        image_count=8,
        point_count=300,
        camera_layout=camera_layout,
        point_layout=PointLayout.PLANE,
        neighbor_count=1,
    )
    scene, graph = _resolved_graph(generator, method)
    _assert_planar_poses_true(scene, graph)
    for pair in graph.view_graph.pairs:
        assert pair.geometry.pose_consistency_error < math.radians(1.0)


def test_rotation_loops_leave_a_planar_chain_unresolved() -> None:
    generator = SceneGenerator(
        image_count=8,
        point_count=300,
        camera_layout=CameraLayout.STRIP,
        point_layout=PointLayout.PLANE,
        neighbor_count=1,
    )
    _, graph = _resolved_graph(generator, PlanarResolutionMethod.ROTATION_LOOPS)
    pairs = graph.view_graph.pairs
    assert all(pair.geometry.is_ambiguous for pair in pairs)
    assert not any(pair.geometry.is_pose_resolved for pair in pairs)


def test_plane_normals_score_each_candidate_against_neighbors() -> None:
    _, graph = _resolved_graph(
        SceneGenerator(
            image_count=4,
            point_count=300,
            camera_layout=CameraLayout.STRIP,
            point_layout=PointLayout.PLANE,
            neighbor_count=1,
        ),
        PlanarResolutionMethod.PLANE_NORMALS,
    )
    view_graph = graph.view_graph
    middle = view_graph.pair_index(1, 2)
    errors = PlaneNormalPlanarConsistencyScorer().errors(view_graph, middle, False)
    # The middle pair shares image 1 with the first pair and image 2 with the last.
    assert errors.shape == (2, 2)
    selected = view_graph.pairs[middle].geometry.selected_pose_index
    assert float(np.max(cast(Float64Array, errors[selected]))) < math.radians(1.0)
    assert float(np.min(cast(Float64Array, errors[1 - selected]))) > math.radians(10.0)
    # Pairs that share too few inliers do not see the same plane.
    unshared = PlaneNormalPlanarConsistencyScorer(minimum_shared_count=10_000)
    assert unshared.errors(view_graph, middle, False).shape == (2, 0)


def test_resolver_validates() -> None:
    with pytest.raises(ValueError, match="max pass count"):
        _ = PlanarAmbiguityResolver(max_pass_count=0)
    with pytest.raises(ValueError, match="max error ratio"):
        _ = PlanarAmbiguityResolver(max_error_ratio=0.0)
    with pytest.raises(ValueError, match="minimum shared count"):
        _ = PlanarAmbiguityResolver(minimum_shared_count=0)
    with pytest.raises(ValueError, match="minimum shared count"):
        _ = PlaneNormalPlanarConsistencyScorer(minimum_shared_count=0)


def test_relative_pose_method_builds_solvers() -> None:
    assert isinstance(
        RelativePoseMethod.FIVE_POINT.solver(TwoViewParameters().distance),
        FivePointRelativePoseSolver,
    )
    assert isinstance(
        RelativePoseMethod.EIGHT_POINT.solver(TwoViewParameters().distance),
        EightPointRelativePoseSolver,
    )
    assert RelativePoseMethod.FIVE_POINT.sample_size == 5
    assert RelativePoseMethod.EIGHT_POINT.sample_size == 8


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="max error"):
        _ = TwoViewParameters(max_error_pixels=0.0)
    with pytest.raises(ValueError, match="minimum inlier count"):
        _ = TwoViewParameters(
            method=RelativePoseMethod.EIGHT_POINT, minimum_inlier_count=7
        )
    with pytest.raises(ValueError, match="planar inlier ratio"):
        _ = TwoViewParameters(planar_inlier_ratio=0.0)
    with pytest.raises(ValueError, match="minimum inlier ratio"):
        _ = TwoViewParameters(minimum_inlier_ratio=1.5)
