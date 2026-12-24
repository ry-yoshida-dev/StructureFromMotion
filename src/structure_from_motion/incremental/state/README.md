# state

## Overview

The model being built: poses, registration, points, and which observations are used, with exact reprojection errors and the export to a finished model.

## Components

| Component | Description |
|---|---|
| [model_state.py](model_state.py) | `ModelState`: mutable poses, points, and used observations, changed only through its transitions |
| [reprojection_errors.py](reprojection_errors.py) | `ReprojectionErrors`: pixel errors through each image's camera model |
| [model_export.py](model_export.py) | `ModelExport`: a `ReconstructedModel` from a model state |
