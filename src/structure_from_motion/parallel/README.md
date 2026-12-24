# parallel

## Overview

Execution of independent, deterministic tasks on a chosen backend, with the results in the order of the tasks.

## Components

| Component | Description |
|---|---|
| [backend.py](backend.py) | `ParallelBackend`: serial, threads, or processes |
| [executor.py](executor.py) | `ParallelExecutor`: a backend with its pool settings, and the map over tasks |
