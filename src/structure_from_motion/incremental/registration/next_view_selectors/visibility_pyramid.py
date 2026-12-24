from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...state import ModelState
from ..next_view_selector import NextViewSelector

_MAX_LEVEL_COUNT = 16


@dataclass(frozen=True)
class VisibilityPyramidNextViewSelector(NextViewSelector):
    """
    Prefer the images whose visible points are many and spread over the image.

    COLMAP's visibility pyramid (Schönberger and Frahm, 2016): level ``l`` of
    ``level_count`` divides the image into ``2^(l+1) x 2^(l+1)`` cells, and each
    occupied cell adds the number of cells of its level to the score, so the
    score grows with both the number and the spread of the points. All candidates
    are scored at once: the cells are numbered in Morton order, so each coarser
    level is a reshape of the occupancy of the finer one.

    Parameters
    ----------
    level_count : int, default 6
        Number of pyramid levels, as in COLMAP.

    Raises
    ------
    ValueError
        If the level count is not in [1, 16].
    """

    level_count: int = 6

    def __post_init__(self) -> None:
        """Validate the level count."""
        if not 1 <= self.level_count <= _MAX_LEVEL_COUNT:
            raise ValueError(
                f"Invalid level count: must lie in [1, {_MAX_LEVEL_COUNT}], got {self.level_count}."
            )

    @override
    def scores(
        self, state: ModelState, images: IntegerArray, is_visible: BoolArray
    ) -> Float64Array:
        """Return the pyramid score of each image."""
        graph = state.graph
        table = graph.observations
        positions = np.full(graph.image_count, -1, dtype=np.int64)
        positions[images] = np.arange(len(images))
        observations = np.flatnonzero(
            is_visible & (positions[table.image_indices] >= 0)
        )
        observation_images = table.image_indices[observations]
        intrinsic_indices = graph.keypoints.image_intrinsics[observation_images]
        sizes = np.array(
            [
                np.asarray(intrinsic.image_size, dtype=np.float64)
                for intrinsic in state.intrinsics
            ]
        )
        corners = np.array(
            [intrinsic.pixel_origin.corner_offset for intrinsic in state.intrinsics]
        )
        side = 1 << self.level_count
        normalized = (
            graph.keypoints.pixels[table.keypoint_rows[observations]]
            - corners[intrinsic_indices, np.newaxis]
        ) / sizes[intrinsic_indices]
        cells = np.clip(np.floor(normalized * side), 0, side - 1).astype(np.int64)
        cell_count = side * side
        keys = positions[observation_images] * cell_count + self._morton(cells)
        flat_occupancy = np.zeros(len(images) * cell_count, dtype=np.bool_)
        flat_occupancy[keys] = True
        occupancy: BoolArray = flat_occupancy.reshape(len(images), cell_count)
        scores = np.zeros(len(images))
        for level in reversed(range(self.level_count)):
            occupied = cast(IntegerArray, np.count_nonzero(occupancy, axis=1))
            scores += occupied * float(1 << (2 * level + 2))
            occupancy = occupancy.reshape(len(images), -1, 4).any(axis=-1)
        return scores

    def _morton(self, cells: IntegerArray) -> IntegerArray:
        # Interleave the bits of the column and row of each cell, (M, 2) -> (M,).
        codes = np.zeros(len(cells), dtype=np.int64)
        for bit in range(self.level_count):
            codes |= ((cells[:, 0] >> bit) & 1) << (2 * bit)
            codes |= ((cells[:, 1] >> bit) & 1) << (2 * bit + 1)
        return codes
