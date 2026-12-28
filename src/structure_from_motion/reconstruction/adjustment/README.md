# adjustment

## Overview

Bundle adjustment of the model: local adjustment around each new image, global adjustment as the model grows, intrinsic refinement, and the gauge, all expressed as BundleAdjustment parameter masks.

## Components

| Component | Description |
|---|---|
| [intrinsic_refinement_parameters.py](intrinsic_refinement_parameters.py) | `IntrinsicRefinementParameters`: which camera parameters are refined, which are tied, and when |
| [parameters.py](parameters.py) | `AdjustmentParameters`: local and global adjusters, refinement rounds, and the global schedule |
| [scheduler.py](scheduler.py) | `AdjustmentScheduler`: when the model has grown enough for global adjustment |
| [model_adjuster.py](model_adjuster.py) | `ModelAdjuster`: local and global adjustment of a model state, with the gauge fixed |
