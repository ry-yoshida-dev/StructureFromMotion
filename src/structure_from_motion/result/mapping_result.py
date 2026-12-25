from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import IntegerArray

from ..correspondence import CorrespondenceGraph
from ..timing import StageTimings
from .reconstructed_model import ReconstructedModel


@dataclass(frozen=True, eq=False)
class MappingResult:
    """
    The models reconstructed from a set of images, and how each image fared.

    Attributes
    ----------
    models : Sequence[ReconstructedModel]
        The models, largest first; images that no pair or track connects end up in
        separate models.
    image_models : IntegerArray
        Model of each input image, -1 where it was not registered, (N,).
    correspondence_graph : CorrespondenceGraph
        Verified pairs and tracks the models were built from, whose tracks
        their ``point_tracks`` index; for the global mapper, the pairs that
        agree with the averaged rotations and the tracks joined from them.
    timings : StageTimings
        Seconds spent in each stage.
    """

    models: Sequence[ReconstructedModel]
    image_models: IntegerArray
    correspondence_graph: CorrespondenceGraph
    timings: StageTimings

    def __post_init__(self) -> None:
        """Store the models as a tuple and the image models read-only."""
        object.__setattr__(self, "models", tuple(self.models))
        self.image_models.setflags(write=False)

    @property
    def registered_image_count(self) -> int:
        """Return the number of images registered in any model."""
        return int(np.count_nonzero(self.image_models >= 0))

    @property
    def registration_ratio(self) -> float:
        """Return the fraction of the input images that were registered."""
        return self.registered_image_count / max(len(self.image_models), 1)
