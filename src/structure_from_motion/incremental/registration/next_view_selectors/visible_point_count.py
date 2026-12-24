from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ...state import ModelState
from ..next_view_selector import NextViewSelector


@dataclass(frozen=True)
class VisiblePointCountNextViewSelector(NextViewSelector):
    """Prefer the images that see the most points of the model."""

    @override
    def scores(
        self, state: ModelState, images: IntegerArray, is_visible: BoolArray
    ) -> Float64Array:
        """Return the number of visible points of each image."""
        table = state.graph.observations
        counts = np.bincount(
            table.image_indices[is_visible], minlength=state.graph.image_count
        )
        return counts[images].astype(np.float64)
