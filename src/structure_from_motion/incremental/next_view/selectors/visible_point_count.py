from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array, IntegerArray

from ....reconstruction.model import ModelState
from ..selector import NextViewSelector


@dataclass(frozen=True)
class VisiblePointCountNextViewSelector(NextViewSelector):
    """Prefer the images that see the most points of the model."""

    @override
    def scores(self, state: ModelState, images: IntegerArray) -> Float64Array:
        """Return the number of visible points of each image."""
        return state.visible_counts[images].astype(np.float64)
