# triangulation

## Overview

Points of the model from the rays of registered images: new tracks, continued tracks, completion after adjustment, and re-triangulation of the tracks of under-reconstructed image pairs.

## Components

| Component | Description |
|---|---|
| [parameters.py](parameters.py) | `TriangulationParameters`: thresholds, angle, and triangulation method |
| [track_triangulator.py](track_triangulator.py) | `TrackTriangulator`: vectorized triangulation of many tracks with trimming of outlying observations |
