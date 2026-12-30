from __future__ import annotations

from typing import cast

import numpy as np
from array_type import Float64Array
from camera_parameter import EquirectangularCameraModel, PixelOrigin, SingleIntrinsic
from view_graph import ImagePair, ViewGraph

from structure_from_motion import (
    CorrespondenceGraph,
    ImageFeatures,
    MatchedImages,
    ModelAdjuster,
    ModelState,
    ObservationFilter,
    StageTimer,
    StructureFromMotionPipeline,
    TrackTriangulator,
)

from .conftest import true_state
from .lens import Lens
from .synthetic_scene import SyntheticScene


def _assert_counters_consistent(state: ModelState) -> None:
    # The incremental counters must equal a count from scratch.
    table = state.graph.observations
    image_count = state.graph.image_count
    used = np.flatnonzero(state.is_used)
    assert np.array_equal(
        state.used_counts,
        np.bincount(table.track_indices[used], minlength=table.track_count),
    )
    assert np.array_equal(
        state.image_used_counts,
        np.bincount(table.image_indices[used], minlength=image_count),
    )
    is_visible = state.is_triangulated[table.track_indices] & state.is_ray_valid
    assert np.array_equal(
        state.visible_counts,
        np.bincount(table.image_indices[is_visible], minlength=image_count),
    )
    assert state.point_count == int(np.count_nonzero(state.is_triangulated))
    # Used observations belong to registered images and triangulated tracks.
    assert np.all(state.is_registered[table.image_indices[used]])
    assert np.all(state.is_triangulated[table.track_indices[used]])


def test_counters_follow_every_change(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    triangulator = TrackTriangulator()
    _ = triangulator.create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    _assert_counters_consistent(state)
    state.register(
        4,
        cast(Float64Array, scene.rotations[4]),
        cast(Float64Array, scene.translations[4]),
    )
    _ = triangulator.triangulate_image(state, 4)
    _assert_counters_consistent(state)
    ModelAdjuster().adjust_global(state)
    _ = ObservationFilter().filter(state)
    _assert_counters_consistent(state)
    tracks = np.flatnonzero(state.is_triangulated)
    state.remove_points(np.concatenate([tracks[:30], tracks[:10]]))
    _assert_counters_consistent(state)
    state.set_intrinsic(0, Lens.PINHOLE.intrinsic(focal_length=720.0))
    _assert_counters_consistent(state)
    state.deregister(2)
    _assert_counters_consistent(state)
    # No point keeps fewer than two used observations.
    assert np.all(state.used_counts[np.flatnonzero(state.is_triangulated)] >= 2)


def test_reset_restores_the_initial_model(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    rays = state.rays.copy()
    is_ray_valid = state.is_ray_valid.copy()
    resolutions = state.image_resolutions.copy()
    focal_length = float(state.intrinsics[0].camera_model.fx)
    for image in range(4):
        state.register(
            image,
            cast(Float64Array, scene.rotations[image]),
            cast(Float64Array, scene.translations[image]),
        )
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    state.set_intrinsic(0, Lens.PINHOLE.intrinsic(focal_length=900.0))
    state.record_failure(5)
    state.deregister(3)
    state.reset()
    assert float(state.intrinsics[0].camera_model.fx) == focal_length
    assert np.array_equal(state.rays, rays)
    assert np.array_equal(state.is_ray_valid, is_ray_valid)
    assert np.array_equal(state.image_resolutions, resolutions)
    assert state.registered_count == 0
    assert state.registration_order == []
    assert not np.any(state.is_filtered)
    assert cast(list[int], state.registration_failures.tolist())[5] == 1
    _assert_counters_consistent(state)
    assert int(np.sum(state.visible_counts)) == 0


def test_observations_across_the_seam_of_a_panorama_are_used() -> None:
    # The first point is behind both cameras, a quarter of a pixel from the seam,
    # and its keypoints lie on opposite edges of the images.
    width, height = 2000, 1000
    intrinsic = SingleIntrinsic(
        camera_model=EquirectangularCameraModel.from_image_size(
            width=width, height=height, corner_offset=-0.5
        ),
        image_size=np.array([width, height]),
        pixel_origin=PixelOrigin.CENTER,
    )
    points = np.random.default_rng(0).uniform(-5.0, 5.0, (60, 3))
    points[0] = [5.0 * np.pi / (2.0 * width), 0.5, -5.0]
    translations: list[Float64Array] = [np.zeros(3), np.array([0.0, 1.0, 0.0])]
    pixels = [
        intrinsic.project(points + offset).pixels.astype(np.float64)
        for offset in translations
    ]
    pixels[1][0, 0] -= width - 0.5
    images = MatchedImages(
        intrinsics=[intrinsic],
        images=[ImageFeatures(0, keypoints) for keypoints in pixels],
        matches=ViewGraph(
            2, [ImagePair(0, 1, np.repeat(np.arange(60)[:, None], 2, axis=1), None)]
        ),
    )
    graph = StructureFromMotionPipeline().correspondences(images, StageTimer())
    state = ModelState(graph, np.ones(2, dtype=np.bool_))
    for image, translation in enumerate(translations):
        state.register(image, np.eye(3), translation)
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    rows = graph.keypoints.rows(np.array([0, 1]), np.array([0, 0]))
    observations = graph.observations.row_observations[rows]
    assert np.all(observations >= 0)
    assert np.all(state.is_used[observations])
