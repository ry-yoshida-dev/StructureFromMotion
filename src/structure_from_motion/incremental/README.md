# incremental

## Overview

Incremental mapping in the manner of COLMAP: start from the best image pair, then register the next best view, triangulate, and refine by local and global bundle adjustment until no image registers, filter the images that no longer hold, and start new models from the remaining images.

## Components

| Component | Description |
|---|---|
| [model/](model/README.md) | The mutable model during mapping, its reprojection errors, and its export |
| [initialization/](initialization/README.md) | Choice of the initial pair and the start of a model |
| [next_view/](next_view/README.md) | Ranking of the images to register next |
| [registration/](registration/README.md) | Absolute pose of the next image |
| [triangulation/](triangulation/README.md) | Creation, continuation, and re-triangulation of points |
| [adjustment/](adjustment/README.md) | Local and global bundle adjustment and their schedule |
| [filtering/](filtering/README.md) | Removal of observations, points, and images that fail the checks |
| [mapper.py](mapper.py) | `IncrementalMapper`: the loop of initialization, registration, triangulation, adjustment, and filtering |
| [parameters.py](parameters.py) | `IncrementalMapperParameters`: settings of every component, and the mapper they build |
