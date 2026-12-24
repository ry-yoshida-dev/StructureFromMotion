from __future__ import annotations

import math
from dataclasses import dataclass, field

from .correspondence import CorrespondenceParameters
from .incremental import IncrementalMapperParameters
from .mapper_parameters import MapperParameters
from .two_view import TwoViewParameters


@dataclass(frozen=True)
class StructureFromMotionParameters:
    """
    Settings of the whole pipeline.

    Parameters
    ----------
    keypoint_standard_deviation : float, default 1.0
        Pixel standard deviation of keypoints without their own covariances,
        which weighs them in bundle adjustment.
    two_view : TwoViewParameters, optional
        Geometric verification of image pairs.
    correspondence : CorrespondenceParameters, optional
        Pair filtering and track building.
    mapper : MapperParameters, optional
        The mapper and its settings; defaults to incremental mapping.
    seed : int, default 0
        Seed of every random choice of the pipeline: each sample consensus run
        of every stage starts from it, so a run is reproducible from this one
        value.

    Raises
    ------
    ValueError
        If the standard deviation is not positive and finite.
    """

    keypoint_standard_deviation: float = 1.0
    two_view: TwoViewParameters = field(default_factory=TwoViewParameters)
    correspondence: CorrespondenceParameters = field(
        default_factory=CorrespondenceParameters
    )
    mapper: MapperParameters = field(default_factory=IncrementalMapperParameters)
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (
            math.isfinite(self.keypoint_standard_deviation)
            and self.keypoint_standard_deviation > 0.0
        ):
            raise ValueError(
                f"Invalid keypoint standard deviation: must be positive and finite, got {self.keypoint_standard_deviation}."
            )
