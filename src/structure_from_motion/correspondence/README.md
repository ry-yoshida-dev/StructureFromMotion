# correspondence

## Overview

The correspondence graph: the verified pairs kept for mapping, the tracks joined from their matches, and an observation table indexed by track and by image.

## Components

| Component | Description |
|---|---|
| [parameters.py](parameters.py) | `CorrespondenceParameters`: which verified pairs are kept and how tracks are built |
| [graph_builder.py](graph_builder.py) | `CorrespondenceGraphBuilder`: from verified pairs to tracks and observations |
| [graph.py](graph.py) | `CorrespondenceGraph`: cameras, keypoints, verified pairs, tracks, and observations, and the graph of fewer pairs or new intrinsics with its tracks joined anew |
| [observation_table.py](observation_table.py) | `ObservationTable`: track observations ordered by track, with an index by image |
