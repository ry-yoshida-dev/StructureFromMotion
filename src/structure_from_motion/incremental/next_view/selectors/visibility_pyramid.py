from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import Float64Array, IntegerArray

from ....reconstruction.model import ModelState
from ..selector import NextViewSelector

_MAX_LEVEL_COUNT = 16
# Finest cells per visible observation up to which dense occupancy grids are used.
_DENSE_CELLS_PER_KEY = 16


@dataclass(frozen=True)
class VisibilityPyramidNextViewSelector(NextViewSelector):
    """
    Prefer the images whose visible points are many and spread over the image.

    COLMAP's visibility pyramid (Schönberger and Frahm, 2016): level ``l`` of
    ``level_count`` divides the image into ``2^(l+1) x 2^(l+1)`` cells, and each
    occupied cell adds the number of cells of its level to the score, so the
    score grows with both the number and the spread of the points. All candidates
    are scored at once with the cells numbered in Morton order, so that a coarser
    cell is a finer one shifted by two bits: dense occupancy grids when the cells
    are few for the observations, as for the usual level counts, and one sort of
    the occupied cells otherwise, so that memory never grows with ``4^L``.

    Parameters
    ----------
    level_count : int, default 6
        Number of pyramid levels, COLMAP's
        ``ObservationManager::kNumPoint3DVisibilityPyramidLevels``.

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
    def scores(self, state: ModelState, images: IntegerArray) -> Float64Array:
        """Return the pyramid score of each image."""
        graph = state.graph
        table = graph.observations
        observations = table.of_images(images)
        observations = observations[
            state.is_triangulated[table.track_indices[observations]]
            & state.is_ray_valid[observations]
        ]
        positions = np.full(graph.image_count, -1, dtype=np.int64)
        positions[images] = np.arange(len(images))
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
        keys = (positions[observation_images] << (2 * self.level_count)) | (
            self._morton(cells)
        )
        if len(images) << (2 * self.level_count) <= _DENSE_CELLS_PER_KEY * len(keys):
            return self._dense_scores(keys, len(images))
        return self._sparse_scores(keys, len(images))

    def _dense_scores(self, keys: IntegerArray, image_count: int) -> Float64Array:
        # Occupancy grids of every image, each coarser level a reshape of the
        # finer one: linear in the cells, which are few for the usual levels.
        occupancy = np.zeros(image_count << (2 * self.level_count), dtype=np.bool_)
        occupancy[keys] = True
        grid = occupancy.reshape(image_count, -1)
        scores = np.zeros(image_count)
        for level in reversed(range(self.level_count)):
            occupied = cast(IntegerArray, np.count_nonzero(grid, axis=1))
            scores += occupied * float(1 << (2 * level + 2))
            grid = np.any(grid.reshape(image_count, -1, 4), axis=-1)
        return scores

    def _sparse_scores(self, keys: IntegerArray, image_count: int) -> Float64Array:
        # One sort orders the cells of every level at once: the key of a cell at
        # a coarser level is its finer key shifted by two bits, so the occupied
        # cells of a level are the runs of equal shifted keys. Memory grows with
        # the observations, not with the 4^L cells of the finest level.
        keys = np.sort(keys)
        key_images = keys >> (2 * self.level_count)
        is_first = np.ones(len(keys), dtype=np.bool_)
        scores = np.zeros(image_count)
        for level in reversed(range(self.level_count)):
            shifted = keys >> (2 * (self.level_count - 1 - level))
            is_first[1:] = np.not_equal(shifted[1:], shifted[:-1])
            occupied = np.bincount(key_images[is_first], minlength=image_count)
            scores += occupied * float(1 << (2 * level + 2))
        return scores

    def _morton(self, cells: IntegerArray) -> IntegerArray:
        # Interleave the bits of the column and row of each cell, (M, 2) -> (M,).
        codes = np.zeros(len(cells), dtype=np.int64)
        for bit in range(self.level_count):
            codes |= ((cells[:, 0] >> bit) & 1) << (2 * bit)
            codes |= ((cells[:, 1] >> bit) & 1) << (2 * bit + 1)
        return codes
