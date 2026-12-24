from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager

from .mapping_stage import MappingStage
from .stage_timings import StageTimings


class StageTimer:
    """Accumulate the running time of pipeline stages."""

    def __init__(self) -> None:
        """Start with no time in any stage."""
        self._seconds: dict[MappingStage, float] = {}

    @contextmanager
    def measure(self, stage: MappingStage) -> Generator[None]:
        """
        Add the time spent in the ``with`` block to ``stage``.

        Nested measurements of other stages are subtracted, so each second counts
        for one stage only.
        """
        start = time.perf_counter()
        nested_before = sum(self._seconds.values())
        yield
        elapsed = time.perf_counter() - start
        nested = sum(self._seconds.values()) - nested_before
        self._seconds[stage] = self._seconds.get(stage, 0.0) + elapsed - nested

    def timings(self) -> StageTimings:
        """Return the accumulated times."""
        return StageTimings(seconds=dict(self._seconds))
