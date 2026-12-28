from __future__ import annotations

from abc import ABC, abstractmethod

from array_type import Float64Array
from view_graph import ViewGraph

from .geometry import TwoViewGeometry


class PlanarConsistencyScorer(ABC):
    """
    Score the candidate poses of a pair by evidence from the other pairs of a view graph.

    A planar pair has two poses that explain its inliers exactly. Other pairs tell
    them apart when they relate the same images or the same plane: each piece of
    evidence is an angle that vanishes, up to noise, for the right candidate.
    """

    @abstractmethod
    def errors(
        self,
        graph: ViewGraph[TwoViewGeometry],
        pair_index: int,
        is_any_candidate: bool,
    ) -> Float64Array:
        """
        Return the errors of the candidate poses of a pair.

        Parameters
        ----------
        graph : ViewGraph[TwoViewGeometry]
            Verified pairs with their candidate and selected poses.
        pair_index : int
            The pair in ``graph.pairs`` whose candidates are scored.
        is_any_candidate : bool
            Whether every other pair offers the candidate that agrees best, rather
            than its selected pose, so that ambiguous pairs can be resolved
            together.

        Returns
        -------
        Float64Array
            Angles in radians with shape (C, T), one row per candidate pose and one
            column per piece of evidence; T is zero without evidence.
        """
