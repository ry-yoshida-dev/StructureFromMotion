from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from ...correspondence import CorrespondenceGraph
from ...two_view import RotationLoops


@dataclass(frozen=True)
class RotationLoopCheck:
    """
    Check the selected relative rotation of a pair against the triangles it closes.

    The two-view geometry resolves the ambiguity of planar pairs by the same
    loops, but a pair can still carry a wrong pose that fits its inliers, such as
    an essential matrix of a nearly planar scene; an initial pair whose loops do
    not close is skipped (see :class:`RotationLoops`).

    Parameters
    ----------
    max_error : float
        Largest median loop error in radians of an accepted pair.
    """

    max_error: float

    def median_error(self, graph: CorrespondenceGraph, pair_index: int) -> float:
        """
        Return the median rotation error in radians of the loops through a pair.

        Returns
        -------
        float
            The median loop error of the selected pose, or zero when the pair has
            no pose or closes no loop.
        """
        view_graph = graph.view_graph
        pose = view_graph.pairs[pair_index].geometry.pose
        if pose is None:
            return 0.0
        errors = RotationLoops.errors(
            view_graph, pair_index, pose.rotation_matrix[np.newaxis], False
        )
        if errors.shape[1] == 0:
            return 0.0
        medians = cast(list[float], np.median(errors, axis=1).tolist())
        return medians[0]

    def is_consistent(self, graph: CorrespondenceGraph, pair_index: int) -> bool:
        """Return whether the median loop error of a pair is within the maximum."""
        return self.median_error(graph, pair_index) <= self.max_error
