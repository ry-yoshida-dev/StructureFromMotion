from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import IntegerArray

from ....correspondence import CorrespondenceGraph
from ..initial_pair_selector import InitialPairSelector


@dataclass(frozen=True)
class WeightedInliersInitialPairSelector(InitialPairSelector):
    """
    Prefer pairs with many inliers seen at wide triangulation angles.

    Each pair scores its inlier count times ``min(1, angle / angle_scale)`` for
    its median triangulation angle, so a pair with a short baseline cannot win by
    its inliers alone: it would triangulate poorly determined depths.

    Parameters
    ----------
    angle_scale : float, default radians(16)
        Median triangulation angle from which a pair counts all of its inliers,
        COLMAP's minimum angle of an initial pair.

    Raises
    ------
    ValueError
        If the angle scale is not positive and finite.
    """

    angle_scale: float = math.radians(16.0)

    def __post_init__(self) -> None:
        """Validate the angle scale."""
        if not (math.isfinite(self.angle_scale) and self.angle_scale > 0.0):
            raise ValueError(
                f"Invalid angle scale: must be positive and finite, got {self.angle_scale}."
            )

    @override
    def order(
        self, graph: CorrespondenceGraph, pair_indices: IntegerArray
    ) -> IntegerArray:
        """Return the candidates by descending weighted inlier count."""
        pairs = graph.view_graph.pairs
        indices = cast(list[int], pair_indices.tolist())
        inliers = np.array(
            [pairs[index].match_count for index in indices],
            dtype=np.float64,
        )
        angles = np.array(
            [pairs[index].geometry.median_triangulation_angle for index in indices],
            dtype=np.float64,
        )
        scores = inliers * np.minimum(1.0, angles / self.angle_scale)
        return np.argsort(-scores, kind="stable")
