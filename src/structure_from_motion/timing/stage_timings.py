from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import override

from .mapping_stage import MappingStage


@dataclass(frozen=True, eq=False)
class StageTimings:
    """
    Seconds spent in each stage of the pipeline.

    Parameters
    ----------
    seconds : Mapping[MappingStage, float]
        Running time of each stage; stages that did not run are missing.
    """

    seconds: Mapping[MappingStage, float]

    def __post_init__(self) -> None:
        """Store a read-only copy covering every stage."""
        complete = {
            stage: float(self.seconds.get(stage, 0.0)) for stage in MappingStage
        }
        object.__setattr__(self, "seconds", MappingProxyType(complete))

    @override
    def __reduce__(
        self,
    ) -> tuple[type[StageTimings], tuple[dict[MappingStage, float]]]:
        """Rebuild from a plain dictionary, as a read-only view cannot be pickled."""
        return type(self), (dict(self.seconds),)

    @property
    def total(self) -> float:
        """Return the summed seconds of all stages."""
        return sum(self.seconds.values())

    def get_seconds(self, stage: MappingStage) -> float:
        """Return the seconds spent in ``stage``."""
        return self.seconds[stage]
