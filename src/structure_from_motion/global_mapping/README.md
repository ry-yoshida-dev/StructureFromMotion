# global_mapping

## Overview

Global mapping in the manner of GLOMAP (Pan et al., 2024): average the relative rotations of the verified pairs and drop the pairs that disagree, position the cameras and points jointly from the rotated rays of the observations that the agreeing pairs support, start a model from each rigid component, and refine it by bundle adjustment with GLOMAP's schedule of filters and re-triangulation. Calibrated and resolved planar pairs give rotations; panoramic pairs give rotations too, but no positions, since joint positioning uses only rays to points; planar pairs left ambiguous are left out of the averaging and trusted afterwards when one of their candidate rotations agrees with the averaged rotations. The model, triangulation, adjustment, and filtering come from [../reconstruction/](../reconstruction/README.md).

## Components

| Component | Description |
|---|---|
| [mapper.py](mapper.py) | `GlobalMapper`: rotations, positions, a model per rigid component, and refinement |
| [parameters.py](parameters.py) | `GlobalMapperParameters`: settings of every stage with GLOMAP's defaults, and the mapper they build |
| [relative_motions.py](relative_motions.py) | `RelativeMotions`: the relative poses of the verified pairs that rotation averaging uses |
| [rotation_estimator.py](rotation_estimator.py) | `GlobalRotationEstimator`: rounds of rotation averaging and of filtering the motions that disagree |
| [rotation_estimate.py](rotation_estimate.py) | `RotationEstimate`: averaged rotations, kept motions, and components |
| [agreeing_pairs.py](agreeing_pairs.py) | `AgreeingPairs`: the pairs whose relative rotation agrees with the averaged rotations |
| [supported_observations.py](supported_observations.py) | `SupportedObservations`: the track observations that an agreeing pair matches |
| [track_positioner.py](track_positioner.py) | `TrackPositioner`: global positioning of the images and tracks, and the start of a model from a rigid component |
| [component_ranking.py](component_ranking.py) | `ComponentRanking`: components renumbered by decreasing size |
| [positioned_tracks.py](positioned_tracks.py) | `PositionedTracks`: the positions with the tracks and observations behind them |
| [global_refiner.py](global_refiner.py) | `GlobalRefiner`: bundle adjustment with tightening filters and re-triangulation |
