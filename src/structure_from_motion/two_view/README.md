# two_view

## Overview

Geometric verification of matched image pairs as COLMAP does it: an essential matrix and a homography fitted by robust estimation, the configuration their inliers imply, the relative pose from the essential matrix or from the decomposition of the homography, and the choice between the two poses of planar pairs by the loops of the view graph.

## Components

| Component | Description |
|---|---|
| [relative_pose_method.py](relative_pose_method.py) | `RelativePoseMethod`: minimal solver of the essential matrix (five-point, eight-point) |
| [configuration.py](configuration.py) | `TwoViewConfiguration`: what a pair's matches determine (calibrated, planar, panoramic, degenerate) |
| [geometry.py](geometry.py) | `TwoViewGeometry`: configuration, candidate and selected poses, and the evidence of a verified pair |
| [parameters.py](parameters.py) | `TwoViewParameters`: thresholds, solvers, classification ratios, and consensus settings |
| [estimator.py](estimator.py) | `TwoViewEstimator`: verification of every pair, serially or in parallel, into a view graph of inlier matches |
| [rotation_loops.py](rotation_loops.py) | `RotationLoops`: rotation errors of the triangles of the view graph through a pair |
| [planar_ambiguity_resolver.py](planar_ambiguity_resolver.py) | `PlanarAmbiguityResolver`: the pose of each planar pair that closes its loops clearly better, or none |
