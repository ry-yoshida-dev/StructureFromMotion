from __future__ import annotations

from enum import Enum


class ParallelBackend(Enum):
    """
    Where independent tasks, such as the verification of image pairs, run.

    Results come back in the order of the tasks and every task is deterministic,
    so all backends give identical results.

    Attributes
    ----------
    SERIAL : ParallelBackend
        One task after another in the calling thread. No start-up cost, and the
        best choice for small inputs.
    THREADS : ParallelBackend
        A pool of threads in the calling process. Cheap to start and shares the
        data, but NumPy releases the interpreter lock only inside its kernels, so
        tasks made of many small array operations, such as pair verification,
        can run slower than serially.
    PROCESSES : ParallelBackend
        A pool of worker processes. Tasks run truly in parallel, at the cost of
        starting the workers and copying each task's arrays to them. Where
        processes are spawned, as on macOS and Windows, the calling script must
        guard its entry point with ``if __name__ == "__main__":``.
    """

    SERIAL = "serial"
    THREADS = "threads"
    PROCESSES = "processes"
