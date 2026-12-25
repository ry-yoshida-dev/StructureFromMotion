from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array, IntegerArray

from ....reconstruction.model import ModelState
from ..selector import NextViewSelector


@dataclass(frozen=True)
class VisiblePointRatioNextViewSelector(NextViewSelector):
    """Prefer the images whose tracked keypoints most often see points of the model."""

    @override
    def scores(self, state: ModelState, images: IntegerArray) -> Float64Array:
        """Return the fraction of the observations of each image that are visible."""
        offsets = state.graph.observations.image_offsets
        totals = offsets[images + 1] - offsets[images]
        ratios: Float64Array = state.visible_counts[images] / np.maximum(totals, 1)
        return ratios
