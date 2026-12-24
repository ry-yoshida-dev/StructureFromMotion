from __future__ import annotations

from abc import ABC, abstractmethod
from typing import cast

import numpy as np
from array_type import BoolArray, IntegerArray

from ...correspondence import CorrespondenceGraph


class InitialPairSelector(ABC):
    """Order the image pairs from which a new model may start."""

    def candidates(
        self, graph: CorrespondenceGraph, is_available: BoolArray
    ) -> IntegerArray:
        """
        Return the indices of the candidate pairs of ``graph.view_graph``, best first.

        Candidates are pairs with a resolved relative pose and a baseline whose
        images are both available. A planar pair whose two poses the other pairs of
        the view graph could not tell apart is no candidate: the wrong pose explains
        the pair as well as the right one, often with a wider triangulation angle,
        and a model grown from it is wrong as a whole while every check of its own
        passes, so such pairs fail closed.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Verified pairs and tracks.
        is_available : BoolArray
            Whether each image may join the model, (N,).
        """
        pairs = graph.view_graph.pairs
        is_available_list = cast(list[bool], is_available.tolist())
        is_candidate = np.array(
            [
                pair.geometry.configuration.is_translation_determined
                and pair.geometry.is_pose_resolved
                and is_available_list[pair.first_image]
                and is_available_list[pair.second_image]
                for pair in pairs
            ],
            dtype=np.bool_,
        )
        indices = np.flatnonzero(is_candidate)
        if len(indices) == 0:
            return indices
        return indices[self.order(graph, indices)]

    @abstractmethod
    def order(
        self, graph: CorrespondenceGraph, pair_indices: IntegerArray
    ) -> IntegerArray:
        """
        Return the order in which candidate pairs are tried.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Verified pairs and tracks.
        pair_indices : IntegerArray
            Candidate pairs, ascending, with shape (C,).

        Returns
        -------
        IntegerArray
            A permutation of ``range(C)``, the best candidate first.
        """
