from __future__ import annotations

from abc import ABC, abstractmethod

from .correspondence import CorrespondenceGraph
from .result import MappedModels
from .timing import StageTimer


class Mapper(ABC):
    """Reconstruct models from a correspondence graph."""

    @abstractmethod
    def reconstruct(
        self, graph: CorrespondenceGraph, timer: StageTimer
    ) -> MappedModels:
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
        MappedModels
            The models, largest first, each image in at most one, and the graph
            whose tracks they index.
        """

    @staticmethod
    def minimum_kept_size(minimum_model_size: int, image_count: int) -> int:
        """
        Return the fewest registered images of a kept model among ``image_count``.

        It is the minimum model size, lowered to half the images when that is
        fewer, as COLMAP's ``CustomizeIncrementalPipelineOptions`` does, but not
        below 2, since a single image is no model. It applies to every model
        but the first, which COLMAP keeps whatever its size.

        Parameters
        ----------
        minimum_model_size : int
            The mapper's minimum model size.
        image_count : int
            Number of images N of the graph.
        """
        return max(2, min(minimum_model_size, image_count // 2))
