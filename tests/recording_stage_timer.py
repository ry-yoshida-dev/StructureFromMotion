from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import override

from structure_from_motion import MappingStage, StageTimer


class RecordingStageTimer(StageTimer):
    """Timer that records every stage as it starts."""

    def __init__(self) -> None:
        super().__init__()
        self.started: list[MappingStage] = []

    @override
    @contextmanager
    def measure(self, stage: MappingStage) -> Generator[None]:
        self.started.append(stage)
        with super().measure(stage):
            yield
