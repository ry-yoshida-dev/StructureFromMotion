from __future__ import annotations

import numpy as np
import pytest

from structure_from_motion import (
    ParallelBackend,
    ParallelExecutor,
    StageTimer,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    TwoViewParameters,
)

from .scene_generator import SceneGenerator


def _square(value: int) -> int:
    return value * value


@pytest.mark.parametrize("backend", list(ParallelBackend))
def test_executor_keeps_the_task_order(backend: ParallelBackend) -> None:
    executor = ParallelExecutor(backend=backend, worker_count=2, chunk_size=3)
    tasks = list(range(20))
    assert executor.map(_square, tasks) == [task * task for task in tasks]
    assert executor.map(_square, []) == []


@pytest.mark.parametrize(
    "backend", [ParallelBackend.THREADS, ParallelBackend.PROCESSES]
)
def test_parallel_verification_is_deterministic(backend: ParallelBackend) -> None:
    scene = SceneGenerator(image_count=8, point_count=200).generate()

    def graph(executor: ParallelExecutor) -> list[tuple[int, int, int]]:
        parameters = StructureFromMotionParameters(
            two_view=TwoViewParameters(execution=executor)
        )
        result = StructureFromMotionPipeline(parameters).correspondences(
            scene.images, StageTimer()
        )
        return [
            (pair.first_image, pair.second_image, pair.match_count)
            for pair in result.view_graph.pairs
        ]

    serial = graph(ParallelExecutor(backend=ParallelBackend.SERIAL))
    parallel = graph(ParallelExecutor(backend=backend, worker_count=2))
    assert serial == parallel
    assert len(serial) > 0


def test_executor_validates() -> None:
    with pytest.raises(ValueError, match="worker count"):
        _ = ParallelExecutor(worker_count=0)
    with pytest.raises(ValueError, match="chunk size"):
        _ = ParallelExecutor(chunk_size=0)
    assert np.isfinite(len(list(ParallelBackend)))
