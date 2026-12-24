# two_view

## Overview

Geometric verification of matched image pairs: the relative pose by robust estimation, the inlier matches, and the configuration that tells whether the pair can start a model.

## Components

| Component | Description |
|---|---|
| [relative_pose_method.py](relative_pose_method.py) | `RelativePoseMethod`: minimal solver of the relative pose (five-point, eight-point) |
| [configuration.py](configuration.py) | `TwoViewConfiguration`: what a pair's matches determine (calibrated, panoramic, degenerate) |
| [geometry.py](geometry.py) | `TwoViewGeometry`: configuration, relative pose, and quality of a verified pair |
| [parameters.py](parameters.py) | `TwoViewParameters`: thresholds, solver, and consensus settings |
| [estimator.py](estimator.py) | `TwoViewEstimator`: verification of every pair into a view graph of inlier matches |
