# result

## Overview

The output of a run: each reconstructed model, the model of each image, and the timings.

## Components

| Component | Description |
|---|---|
| [reconstructed_model.py](reconstructed_model.py) | `ReconstructedModel`: poses, intrinsics, points, and observations of one model, also as a bundle adjustment problem |
| [mapped_models.py](mapped_models.py) | `MappedModels`: the models of a mapper and the correspondence graph whose tracks they index |
| [mapping_result.py](mapping_result.py) | `MappingResult`: the models, the model of each image, the correspondence graph, and the timings |
