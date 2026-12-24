from __future__ import annotations

from abc import ABC, abstractmethod

from .correspondence import CorrespondenceGraph
from .result import ReconstructedModel
from .timing import StageTimer


class Mapper(ABC):
    """Reconstruct models from a correspondence graph."""

    @abstractmethod
    def reconstruct(
        self, graph: CorrespondenceGraph, timer: StageTimer
    ) -> list[ReconstructedModel]:
        """
        Reconstruct every model the graph supports.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Verified pairs, tracks, keypoints, and intrinsics.
        timer : StageTimer
            Accumulates the time of each stage.

        Returns
        -------
        list[ReconstructedModel]
            The models, largest first; each image is in at most one.
        """
