from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass

from .backend import ParallelBackend


@dataclass(frozen=True)
class ParallelExecutor:
    """
    Run independent tasks on a backend and return their results in order.

    Parameters
    ----------
    backend : ParallelBackend, default ParallelBackend.SERIAL
        Where the tasks run. Serial by measurement: verifying the pairs of 50
        images took 6.0 s serially, 8.1 s and 12.6 s on two and four threads,
        which contend for the interpreter lock, and 6.5 s and 5.5 s on two and
        four processes, which pay for their start-up; at 100 images four
        processes took 8.1 s against 22.1 s serially. Choose ``PROCESSES`` for
        large inputs.
    worker_count : int or None, default None
        Threads or processes of a pool; None for the number of processors.
    chunk_size : int, default 8
        Tasks sent to a worker process at once, which amortizes the transfer.

    Raises
    ------
    ValueError
        If the worker count or chunk size is not positive.
    """

    backend: ParallelBackend = ParallelBackend.SERIAL
    worker_count: int | None = None
    chunk_size: int = 8

    def __post_init__(self) -> None:
        """Validate the pool settings."""
        if self.worker_count is not None and self.worker_count < 1:
            raise ValueError(
                f"Invalid worker count: must be positive, got {self.worker_count}."
            )
        if self.chunk_size < 1:
            raise ValueError(
                f"Invalid chunk size: must be positive, got {self.chunk_size}."
            )

    def map[T, R](self, function: Callable[[T], R], tasks: Sequence[T]) -> list[R]:
        """
        Apply ``function`` to every task.

        Parameters
        ----------
        function : Callable
            A picklable function for ``PROCESSES``, such as a method of a frozen
            dataclass.
        tasks : Sequence
            The arguments of each call; picklable for ``PROCESSES``.

        Returns
        -------
        list
            The result of each task, in the order of ``tasks``.
        """
        if len(tasks) < 2 or self.backend is ParallelBackend.SERIAL:
            return [function(task) for task in tasks]
        if self.backend is ParallelBackend.THREADS:
            with ThreadPoolExecutor(max_workers=self.worker_count) as pool:
                return list(pool.map(function, tasks))
        with ProcessPoolExecutor(max_workers=self.worker_count) as pool:
            return list(pool.map(function, tasks, chunksize=self.chunk_size))
