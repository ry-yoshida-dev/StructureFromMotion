# global_mapping

## Overview

Global mapping in the manner of GLOMAP (Pan et al., 2024): calibrate the focal lengths that are not known from the verified pairs and estimate their relative poses anew, average the relative rotations of the verified pairs and drop the pairs that disagree, join the matches of the pairs that agree into tracks anew, as GLOMAP's `TrackEngine` does, so that a dropped wrong pair fuses no tracks, position the cameras and points jointly from the rotated rays of those tracks, start a model from each rigid component, split where only points at depths far from those of their images hold it together, refine it by bundle adjustment with GLOMAP's schedule of filters, and, as GLOMAP's step 7 does, triangulate its points anew from every verified pair whose matches agree with the refined models, so that pairs that rotation averaging dropped, such as the cut where L1 averaging put the closure error of a ring biased by a wrong focal length, close their loops again while wrong matches stay out. The models index the tracks of that last graph, which the mapper returns with them.

Calibrated and resolved planar pairs give rotations. Panoramic pairs give rotations too, and their matches join tracks whose rays position the cameras and points; only their translation direction, which they do not determine, is unused, and joint positioning does not need it. Planar pairs that the other pairs left ambiguous, or resolved to the candidate that rotation averaging then dropped, are tried again after averaging and trusted when one of their candidate rotations agrees with the averaged rotations. An image that only planar pairs left ambiguous connect gets no rotation and no model, whereas GLOMAP, which estimates an essential matrix for every pair, still averages one; the incremental mapper can register such an image by its points. The model, triangulation, adjustment, and filtering come from [../reconstruction/](../reconstruction/README.md).

## Components

| Component | Description |
|---|---|
| [mapper.py](mapper.py) | `GlobalMapper`: rotations, positions, a model per rigid component, and refinement |
| [mapper_parameters.py](mapper_parameters.py) | `GlobalMapperParameters`: settings of every stage with GLOMAP's defaults, and the mapper they build |
| [relative_motions.py](relative_motions.py) | `RelativeMotions`: the relative poses of the verified pairs that rotation averaging uses |
| [view_graph_calibrator.py](view_graph_calibrator.py) | `ViewGraphCalibrator`: focal lengths that are not known, from the verified pairs, and the relative poses they imply |
| [rotation_estimator.py](rotation_estimator.py) | `GlobalRotationEstimator`: rounds of rotation averaging and of filtering the motions that disagree |
| [rotation_estimate.py](rotation_estimate.py) | `RotationEstimate`: averaged rotations, kept motions, and components |
| [agreeing_pair_selector.py](agreeing_pair_selector.py) | `AgreeingPairSelector`: selection of the pairs whose relative rotation agrees with the averaged rotations |
| [track_positioner.py](track_positioner.py) | `TrackPositioner`: global positioning of the images and tracks, and the start of a model from a rigid component |
| [scale_consistent_component_splitter.py](scale_consistent_component_splitter.py) | `ScaleConsistentComponentSplitter`: the split of the rigid components of the positioning where only points at inconsistent depths hold them together |
| [component_ranker.py](component_ranker.py) | `ComponentRanker`: renumbering of components by decreasing size |
| [positioned_tracks.py](positioned_tracks.py) | `PositionedTracks`: the positions with the tracks and observations behind them |
| [global_refiner.py](global_refiner.py) | `GlobalRefiner`: bundle adjustment with tightening filters |
| [consistent_match_filter.py](consistent_match_filter.py) | `ConsistentMatchFilter`: selection of the matches of every verified pair that agree with refined models |
| [global_retriangulator.py](global_retriangulator.py) | `GlobalRetriangulator`: re-triangulation of the refined models from every verified pair, with COLMAP's rounds of point adjustment |
