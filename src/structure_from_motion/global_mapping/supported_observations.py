from __future__ import annotations

import numpy as np
from array_type import BoolArray

from ..correspondence import CorrespondenceGraph


class SupportedObservations:
    """
    The track observations that an inlier match of a trusted pair supports.

    GLOMAP builds its tracks anew from the pairs that survive rotation
    averaging. Here the tracks of the correspondence graph are kept, so that a
    model's points refer to them as the incremental mapper's do, and only the
    observations that some trusted pair matches enter global positioning: an
    observation joined to its track only through rejected pairs is left out.
    """

    @staticmethod
    def mask(graph: CorrespondenceGraph, is_pair_trusted: BoolArray) -> BoolArray:
        """
        Return whether each observation is matched by a trusted pair, (O,).

        Parameters
        ----------
        graph : CorrespondenceGraph
            Tracks, keypoints, and verified pairs.
        is_pair_trusted : BoolArray
            Whether each pair of the view graph is trusted, (P,).
        """
        offsets = graph.keypoints.offsets
        rows: list[np.ndarray] = []
        for index in np.flatnonzero(is_pair_trusted).tolist():
            pair = graph.view_graph.pairs[index]
            matches = np.asarray(pair.matches, dtype=np.int64).reshape(-1, 2)
            first, second = pair.first_image, pair.second_image
            rows.append(offsets[first : first + 1] + matches[:, 0])
            rows.append(offsets[second : second + 1] + matches[:, 1])
        table = graph.observations
        is_supported = np.zeros(table.count, dtype=np.bool_)
        if rows:
            observations = table.row_observations[np.concatenate(rows)]
            is_supported[observations[observations >= 0]] = True
        return is_supported
