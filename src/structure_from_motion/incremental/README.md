# incremental

## Overview

Incremental mapping in the manner of COLMAP: start from the best image pair, then register the next best view, triangulate, and refine by local and global bundle adjustment until no image registers, filter the images that no longer hold, and start new models from the remaining images. The model, triangulation, adjustment, and filtering it shares with other mappers live in [../reconstruction/](../reconstruction/README.md).

## Components

| Component | Description |
|---|---|
| [initialization/](initialization/README.md) | Choice of the initial pair and the start of a model |
| [next_view/](next_view/README.md) | Ranking of the images to register next |
| [registration/](registration/README.md) | Absolute pose of the next image |
| [mapper.py](mapper.py) | `IncrementalMapper`: the loop of initialization, registration, triangulation, adjustment, and filtering |
| [mapper_parameters.py](mapper_parameters.py) | `IncrementalMapperParameters`: settings of every component, and the mapper they build |
