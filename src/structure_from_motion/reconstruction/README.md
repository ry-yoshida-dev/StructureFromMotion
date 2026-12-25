# reconstruction

## Overview

The model a mapper builds and the steps every mapper shares: its mutable state and export, triangulation of tracks, bundle adjustment, and the filtering of observations, points, and images.

## Components

| Component | Description |
|---|---|
| [model/](model/README.md) | The mutable model during mapping, its reprojection errors, and its export |
| [triangulation/](triangulation/README.md) | Creation, continuation, and re-triangulation of points |
| [adjustment/](adjustment/README.md) | Local and global bundle adjustment and their schedule |
| [filtering/](filtering/README.md) | Removal of observations, points, and images that fail the checks |
