from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..correspondence import CorrespondenceGraph
from .reconstructed_model import ReconstructedModel


@dataclass(frozen=True, eq=False)
class MappedModels:
    """
    The models of a mapper and the correspondence graph whose tracks they index.

    The incremental mapper keeps the graph it was given; the global mapper
    joins its tracks anew from the pairs that agree with the averaged
    rotations, as GLOMAP does, so its models index that graph instead.

    Attributes
    ----------
    models : Sequence[ReconstructedModel]
        The models, largest first; each image is in at most one.
    correspondence_graph : CorrespondenceGraph
        The graph whose tracks the models' ``point_tracks`` index.
    """

    models: Sequence[ReconstructedModel]
    correspondence_graph: CorrespondenceGraph

    def __post_init__(self) -> None:
        """Store the models as a tuple."""
        object.__setattr__(self, "models", tuple(self.models))
