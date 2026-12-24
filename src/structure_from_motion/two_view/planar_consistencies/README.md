# planar_consistencies

## Overview

The evidence that tells the two poses of a planar pair apart, one implementation of `PlanarConsistency` each.

## Components

| Component | Description |
|---|---|
| [rotation_loop.py](rotation_loop.py) | `RotationLoopPlanarConsistency`: rotation errors of the triangles of the view graph through the pair |
| [plane_normal.py](plane_normal.py) | `PlaneNormalPlanarConsistency`: agreement of the plane normal with the planar pairs that share an image and the plane, which needs no loop |
