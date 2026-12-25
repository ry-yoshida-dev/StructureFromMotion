# structure_from_motion

## Overview

Incremental structure from motion on matched keypoints: two-view geometry, the correspondence graph, and the mapper that reconstructs camera poses, intrinsics, and points.

## Components

| Component | Description |
|---|---|
| [features/](features/README.md) | Input keypoints and matches, and their flat tables |
| [consensus/](consensus/README.md) | Robust estimation settings shared by every estimator |
| [two_view/](two_view/README.md) | Verification and relative pose of each matched image pair |
| [correspondence/](correspondence/README.md) | Verified pairs and the tracks built from them |
| [reconstruction/](reconstruction/README.md) | The model during mapping, triangulation, bundle adjustment, and filtering, shared by the mappers |
| [incremental/](incremental/README.md) | The incremental mapper and its components |
| [parallel/](parallel/README.md) | Execution of independent tasks on serial, thread, or process backends |
| [result/](result/README.md) | Reconstructed models and the outcome of a run |
| [timing/](timing/README.md) | Seconds spent in each stage |
| [mapper.py](mapper.py) | `Mapper`: interface of mappers from a correspondence graph to models |
| [mapper_parameters.py](mapper_parameters.py) | `MapperParameters`: interface of mapper settings that build their mapper |
| [pipeline.py](pipeline.py) | `StructureFromMotionPipeline`: two-view geometry, correspondences, and mapping in order |
| [pipeline_parameters.py](pipeline_parameters.py) | `StructureFromMotionParameters`: settings of every stage of the pipeline |
| [py.typed](py.typed) | Marker declaring the package as typed for static analysers |
