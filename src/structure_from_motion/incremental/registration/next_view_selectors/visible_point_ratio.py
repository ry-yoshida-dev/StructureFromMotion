from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...state import ModelState
from ..next_view_selector import NextViewSelector


@dataclass(frozen=True)
class VisiblePointRatioNextViewSelector(NextViewSelector):
    """Prefer the images whose tracked keypoints most often see points of the model."""

    @override
    def scores(
        self, state: ModelState, images: IntegerArray, is_visible: BoolArray
    ) -> Float64Array:
        """Return the fraction of the observations of each image that are visible."""
        table = state.graph.observations
        image_count = state.graph.image_count
        visible = np.bincount(table.image_indices[is_visible], minlength=image_count)
        totals = np.bincount(table.image_indices, minlength=image_count)
        return visible[images] / np.maximum(totals[images], 1)
