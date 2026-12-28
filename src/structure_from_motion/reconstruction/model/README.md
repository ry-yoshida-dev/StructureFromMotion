# model

## Overview

The model being built: poses, registration, points, and which observations are used, with per-image and per-track counters kept up to date by every transition, exact reprojection errors, and the export to a finished model.

## Components

| Component | Description |
|---|---|
| [state.py](state.py) | `ModelState`: mutable poses, points, used observations, and their counters, changed only through its transitions |
| [reprojection_errors.py](reprojection_errors.py) | `ReprojectionErrors`: pixel errors through each image's camera model |
| [exporter.py](exporter.py) | `ModelExporter`: a `ReconstructedModel` from a model state |
