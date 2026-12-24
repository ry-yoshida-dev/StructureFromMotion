# initialization

## Overview

The start of a model from an image pair: candidates ordered by a selector, a rotation loop check against twisted relative poses, and acceptance by point count and triangulation angle, relaxed when no pair passes.

## Components

| Component | Description |
|---|---|
| [initial_pair_selector.py](initial_pair_selector.py) | `InitialPairSelector`: interface of the order in which candidate pairs are tried |
| [initial_pair_selectors/](initial_pair_selectors/README.md) | The orders of candidate pairs |
| [initial_pair_method.py](initial_pair_method.py) | `InitialPairMethod`: choice of the selector |
| [rotation_loop_check.py](rotation_loop_check.py) | `RotationLoopCheck`: agreement of a pair's rotation with the triangles of the view graph |
| [parameters.py](parameters.py) | `InitializationParameters`: selector, thresholds, relaxation, and loop tolerance |
| [model_initializer.py](model_initializer.py) | `ModelInitializer`: registration, triangulation, and adjustment of the first pair |
