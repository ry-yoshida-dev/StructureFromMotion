from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest
from array_type import Float64Array
from camera_parameter import RadialTangentialCameraModel, SingleIntrinsic

from structure_from_motion import (
    CorrespondenceGraph,
    FilterParameters,
    ImageFilter,
    ModelAdjuster,
    ModelExporter,
    ObservationFilter,
    ReprojectionErrors,
    TrackTriangulator,
)

from .conftest import true_state
from .lens import Lens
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
    assert np.all(ReprojectionErrors.compute_used(state, used) <= 4.0)
    assert np.all(state.used_counts[np.flatnonzero(state.is_triangulated)] >= 2)


def test_filter_removes_points_whose_observations_adjustment_dropped(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    # Points behind the cameras: adjustment drops all of their observations.
    tracks = np.flatnonzero(state.is_triangulated)[:5]
    center = np.mean(state.camera_centers[:4], axis=0)
    state.set_points(tracks, center + 3.0 * (center - state.points[tracks]))
    ModelAdjuster().adjust_global(state)
    assert not np.any(state.used_counts[tracks])
    _ = ObservationFilter().filter_errors(state, tracks[:2])
    assert not np.any(state.is_triangulated[tracks[:2]])
    _ = ObservationFilter().filter(state)
    assert not np.any(state.is_triangulated[tracks])
    assert int(np.min(ModelExporter.export(state).track_lengths)) >= 2


def test_filter_removes_narrow_points(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    point_count = state.point_count
    assert point_count > 0
    narrow = ObservationFilter(
        FilterParameters(minimum_triangulation_angle=math.radians(89.0))
    )
    # Checking the reprojection errors only, as GLOMAP's rounds do, keeps them.
    assert narrow.filter_errors(state) == 0
    assert state.point_count == point_count
    _ = narrow.filter(state)
    assert state.point_count == 0


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="max error"):
        _ = FilterParameters(max_error_pixels=-1.0)
    with pytest.raises(ValueError, match="focal length ratios"):
        _ = FilterParameters(minimum_focal_length_ratio=2.0, max_focal_length_ratio=1.0)
    with pytest.raises(ValueError, match="image filter start count"):
        _ = FilterParameters(image_filter_start_count=-1)


def test_image_filter_deregisters_images_without_points(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    # Image 4 is registered, but none of its observations joins a point.
    state.register(
        4,
        cast(Float64Array, scene.rotations[4]),
        cast(Float64Array, scene.translations[4]),
    )
    image_filter = ImageFilter()
    # A growing model below the start count is not filtered.
    assert image_filter.filter(state, is_final=False) == []
    assert image_filter.filter(state, is_final=True) == [4]
    assert not state.is_registered[4]
    assert state.is_filtered[4]
    assert 4 not in state.registration_order
    model = ModelExporter.export(state)
    assert cast(list[int], model.image_indices.tolist()) == [0, 1, 2, 3]
    assert np.all(np.bincount(model.observation_images) > 0)


def test_image_filter_repeats_while_images_lose_their_points(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    # Image 3 keeps 20 points that only image 2 also sees, and image 2 these and
    # 30 others: without image 3, image 2 falls below the minimum of 50.
    table = graph.observations
    full = np.flatnonzero(state.is_triangulated & np.equal(state.used_counts, 4))
    images, tracks = table.image_indices, table.track_indices
    is_shared = np.isin(tracks, full[:20])
    is_other = np.isin(tracks, full[20:50])
    state.discard(
        np.flatnonzero(
            (np.less(images, 2) & is_shared)
            | (np.equal(images, 2) & ~is_shared & ~is_other)
            | (np.equal(images, 3) & ~is_shared)
        )
    )
    counts = cast(list[int], state.image_used_counts.tolist())
    assert counts[2:4] == [50, 20]
    image_filter = ImageFilter(FilterParameters(minimum_image_observation_count=50))
    assert image_filter.filter(state, is_final=True) == [2, 3]
    assert np.all(state.image_used_counts[[0, 1]] >= 50)


def test_image_filter_deregisters_bogus_cameras(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2, 3])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    image_filter = ImageFilter()
    assert not image_filter.is_bogus(state.intrinsics[0])
    assert image_filter.filter(state, is_final=True) == []
    # A focal length of 5 % of the image side is out of the ratio window.
    collapsed = Lens.PINHOLE.intrinsic(focal_length=0.05 * 1024.0)
    assert image_filter.is_bogus(collapsed)
    assert image_filter.is_bogus(Lens.PINHOLE.intrinsic(focal_length=11.0 * 1024.0))
    distorted = Lens.RADIAL_TANGENTIAL.intrinsic()
    assert not image_filter.is_bogus(distorted)
    values = np.asarray(distorted.camera_model.parameters, dtype=np.float64).copy()
    values[distorted.camera_model.parameter_names().index("k1")] = 1.5
    assert image_filter.is_bogus(
        SingleIntrinsic(
            camera_model=RadialTangentialCameraModel(parameters=values),
            image_size=distorted.image_size,
            pixel_origin=distorted.pixel_origin,
        )
    )
    state.set_intrinsic(0, collapsed)
    assert image_filter.filter(state, is_final=True) == [0, 1, 2, 3]
    assert state.registered_count == 0
    assert state.point_count == 0
    assert int(np.count_nonzero(state.is_used)) == 0
