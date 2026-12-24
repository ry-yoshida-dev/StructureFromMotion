from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import IntegerArray

from ....correspondence import CorrespondenceGraph
from ..initial_pair_selector import InitialPairSelector


@dataclass(frozen=True)
class MostConnectedImageInitialPairSelector(InitialPairSelector):
    """
    Start from the image with the most track observations, as COLMAP did.

    Images are tried in descending order of their observations, each with its
    partners in descending order of their inlier matches.
    """

    @override
    def order(
        self, graph: CorrespondenceGraph, pair_indices: IntegerArray
    ) -> IntegerArray:
        """Return the candidates by image connectivity, then partner inliers."""
        pairs = graph.view_graph.pairs
        indices = cast(list[int], pair_indices.tolist())
        image_pairs = np.array(
            [pairs[index].images for index in indices], dtype=np.int64
        ).reshape(-1, 2)
        inliers = np.array(
            [pairs[index].match_count for index in indices],
            dtype=np.int64,
        )
        connectivity = np.bincount(
            graph.observations.image_indices, minlength=graph.image_count
        )
        # The better connected image of each pair decides when the pair is tried.
        leading = np.maximum(
            connectivity[image_pairs[:, 0]] * graph.image_count - image_pairs[:, 0],
            connectivity[image_pairs[:, 1]] * graph.image_count - image_pairs[:, 1],
        )
        return np.lexsort((-inliers, -leading))
