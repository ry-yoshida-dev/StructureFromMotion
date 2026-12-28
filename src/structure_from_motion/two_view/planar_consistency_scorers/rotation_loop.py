from __future__ import annotations

from dataclasses import dataclass
from typing import override

import numpy as np
from array_type import Float64Array
from view_graph import ViewGraph

from ..geometry import TwoViewGeometry
from ..planar_consistency_scorer import PlanarConsistencyScorer
from ..rotation_loop_error_calculator import RotationLoopErrorCalculator


@dataclass(frozen=True)
class RotationLoopPlanarConsistencyScorer(PlanarConsistencyScorer):
    """
    Score the candidates of a pair by the triangles of the view graph through it.

    One column per image paired with both images of the pair (see
    :class:`RotationLoopErrorCalculator`). Needs loops: a chain of pairs gives no evidence.
    """

    @override
    def errors(
        self,
        graph: ViewGraph[TwoViewGeometry],
        pair_index: int,
        is_any_candidate: bool,
    ) -> Float64Array:
        """Return the rotation errors of the loops through the pair, (C, T)."""
        geometry = graph.pairs[pair_index].geometry
        rotations = np.array(
            [pose.rotation_matrix for pose in geometry.candidate_poses],
            dtype=np.float64,
        ).reshape(-1, 3, 3)
        return RotationLoopErrorCalculator.errors(
            graph, pair_index, rotations, is_any_candidate
        )
