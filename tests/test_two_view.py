from __future__ import annotations

import math

import numpy as np
import pytest
from multi_view_geometry import (
    EightPointRelativePoseSolver,
    FivePointRelativePoseSolver,
)

from structure_from_motion import (
    CorrespondenceGraph,
    PlanarAmbiguityResolver,
    RelativePoseMethod,
    StageTimer,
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


def test_verify_marks_too_few_matches_degenerate() -> None:
    generator = np.random.default_rng(2)
    first, second = _rays(generator, np.eye(3), np.array([1.0, 0.0, 0.0]), 10)
    estimator = TwoViewEstimator()
    geometry, inliers = estimator.verify(first, second, _THRESHOLD, None)
    assert geometry.configuration is TwoViewConfiguration.DEGENERATE
    assert not geometry.configuration.is_verified
    assert geometry.pose is None
    assert len(inliers) == 0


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


def test_planar_ambiguity_is_resolved_by_loops() -> None:
    scene = SceneGenerator(
        image_count=12,
        point_count=300,
        camera_layout=CameraLayout.FORWARD_MOTION,
        point_layout=PointLayout.PLANE,
    ).generate()
    graph = StructureFromMotionPipeline().correspondences(scene.images, StageTimer())
    planar = [
        pair
        for pair in graph.view_graph.pairs
        if pair.geometry.configuration is TwoViewConfiguration.PLANAR
    ]
    assert len(planar) >= 0.8 * graph.view_graph.pair_count
    assert sum(pair.geometry.is_ambiguous for pair in planar) > 0
    for pair in planar:
        pose = pair.geometry.pose
        assert pose is not None
        true_relative = scene.rotations[[pair.second_image]] @ np.swapaxes(
            scene.rotations[[pair.first_image]], -1, -2
        )
        np.testing.assert_allclose(
            pose.rotation_matrix[np.newaxis], true_relative, atol=5e-3
        )


def test_resolver_validates() -> None:
    with pytest.raises(ValueError, match="max pass count"):
        _ = PlanarAmbiguityResolver(max_pass_count=0)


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
