from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import Float64Array

from structure_from_motion import (
    CorrespondenceGraph,
    ModelState,
    NextViewMethod,
    NextViewParameters,
    TrackTriangulator,
    VisibilityPyramidNextViewSelector,
    VisiblePointCountNextViewSelector,
    VisiblePointRatioNextViewSelector,
)

from .conftest import true_state
from .synthetic_scene import SyntheticScene


def _colmap_pyramid_score(
    pixels: Float64Array, size: Float64Array, levels: int
) -> float:
    # COLMAP's VisibilityPyramid::SetPoint, one point at a time.
    pyramid = [
        np.zeros((2 ** (level + 1),) * 2, dtype=np.int64) for level in range(levels)
    ]
    score = 0.0
    width, height = cast(list[float], size.tolist())
    side = 1 << levels
    for x, y in cast(list[list[float]], pixels.tolist()):
        column = min(max(int((x + 0.5) / width * side), 0), side - 1)
        row = min(max(int((y + 0.5) / height * side), 0), side - 1)
        for level in reversed(range(levels)):
            cells = pyramid[level]
            cells[row, column] += 1
            if cells[row, column] == 1:
                score += cells.size
            column >>= 1
            row >>= 1
    return score


@pytest.fixture(scope="module")
def state(scene: SyntheticScene, graph: CorrespondenceGraph) -> ModelState:
    state = true_state(scene, graph, [0, 1, 2])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    return state


# Four levels score with dense occupancy grids, nine with sorted cell keys.
@pytest.mark.parametrize("level_count", [4, 9])
def test_visibility_pyramid_matches_colmap(state: ModelState, level_count: int) -> None:
    graph = state.graph
    table = graph.observations
    is_visible = state.is_triangulated[table.track_indices] & state.is_ray_valid
    images = np.array([3, 4, 15])
    scores = VisibilityPyramidNextViewSelector(level_count=level_count).scores(
        state, images
    )
    size = np.asarray(state.intrinsics[0].image_size, dtype=np.float64)
    image_list = cast(list[int], images.tolist())
    score_list = cast(list[float], scores.tolist())
    for image, score in zip(image_list, score_list, strict=True):
        observations = table.of_image(image)
        observations = observations[is_visible[observations]]
        pixels = graph.keypoints.pixels[table.keypoint_rows[observations]]
        assert score == _colmap_pyramid_score(pixels, size, level_count)


def test_counts_and_ratios(state: ModelState) -> None:
    table = state.graph.observations
    is_visible = state.is_triangulated[table.track_indices] & state.is_ray_valid
    images = np.array([3, 8])
    counts = VisiblePointCountNextViewSelector().scores(state, images)
    ratios = VisiblePointRatioNextViewSelector().scores(state, images)
    count_list = cast(list[float], counts.tolist())
    ratio_list = cast(list[float], ratios.tolist())
    for position, image in enumerate(cast(list[int], images.tolist())):
        observations = table.of_image(image)
        visible = int(np.count_nonzero(is_visible[observations]))
        assert count_list[position] == visible
        assert ratio_list[position] == pytest.approx(visible / len(observations))


@pytest.mark.parametrize("method", list(NextViewMethod))
def test_rank_filters_candidates(state: ModelState, method: NextViewMethod) -> None:
    selector = NextViewParameters(method=method).build_selector()
    ranked = selector.rank(state, minimum_visible_count=30, max_failure_count=3)
    assert len(ranked) > 0
    assert not np.any(state.is_registered[ranked])
    # The images next to the registered ones see the most points.
    assert cast(list[int], ranked.tolist())[0] in {3, 4, 5, 13, 14, 15}
    assert (
        len(selector.rank(state, minimum_visible_count=10_000, max_failure_count=3))
        == 0
    )


def test_rank_skips_failed_images(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    selector = VisiblePointCountNextViewSelector()
    best = cast(list[int], selector.rank(state, 30, 1).tolist())[0]
    state.record_failure(best)
    assert best not in cast(list[int], selector.rank(state, 30, 1).tolist())


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="level count"):
        _ = NextViewParameters(pyramid_level_count=0)
