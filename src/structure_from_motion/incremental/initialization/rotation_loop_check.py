from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np

from ...correspondence import CorrespondenceGraph
from ...two_view import RotationLoops


@dataclass(frozen=True)
class RotationLoopCheck:
    """
    Check the pose of a resolved planar pair against the triangles it closes.

    The loops of the view graph choose between the two poses of a planar pair
    (see :class:`PlanarAmbiguityResolver`) by comparing them, which stays right
    when the intrinsics are somewhat off; this check also bounds the error of the
    chosen pose, so that a pair resolved by loops through wrong neighbors does not
    start a model. Its bound doubles with each relaxation of the initialization,
    since loops through intrinsics far off do not close tightly. Pairs with a
    single pose have nothing to choose from and pass.

    Parameters
    ----------
    max_error : float
        Largest median loop error in radians of an accepted pair before relaxation.
    """

    max_error: float

    def median_error(
        self, graph: CorrespondenceGraph, pair_index: int, pose_index: int
    ) -> float | None:
        """
        Return the median rotation error in radians of the loops through a pair.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Verified pairs and tracks.
        pair_index : int
            The pair in ``graph.view_graph.pairs``.
        pose_index : int
            The candidate pose of the pair whose loops are measured.

        Returns
        -------
        float or None
            The median loop error of the pose, or None when the pair closes no
            loop, so that the error is unknown.
        """
        view_graph = graph.view_graph
        geometry = view_graph.pairs[pair_index].geometry
        rotation = geometry.candidate_poses[pose_index].rotation_matrix
        errors = RotationLoops.errors(
            view_graph, pair_index, rotation[np.newaxis], False
        )
        if errors.shape[1] == 0:
            return None
        medians = cast(list[float], np.median(errors, axis=1).tolist())
        return medians[0]

    def is_consistent(
        self, graph: CorrespondenceGraph, pair_index: int, relaxation: int
    ) -> bool:
        """
        Return whether a pair passes the check after ``relaxation`` relaxations.

        Only the selected poses of resolved ambiguous pairs are checked; an
        ambiguous pair that is unresolved or closes no loop fails.
        """
        geometry = graph.view_graph.pairs[pair_index].geometry
        if not geometry.is_ambiguous:
            return True
        if not geometry.is_pose_resolved:
            return False
        error = self.median_error(graph, pair_index, geometry.selected_pose_index)
        return error is not None and error <= self.max_error * (1 << relaxation)
