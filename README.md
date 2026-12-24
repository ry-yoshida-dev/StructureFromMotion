# StructureFromMotion

## Overview

Incremental structure from motion in the manner of COLMAP, on keypoints and putative matches from any feature matcher. Each matched pair is verified by both an essential matrix and a homography and classified as calibrated, planar, panoramic (a pure rotation), or degenerate; planar pairs take their pose from the decomposition of the homography, with its two-fold ambiguity resolved by the rotation loops of the view graph, and panoramic pairs join tracks but never start a model. The mapper grows each model from its best image pair: it registers the next best view by robust P3P, triangulates tracks, refines by local and global bundle adjustment with a shared focal length, and filters outliers. Images that no track connects end up in separate models. Geometry works on unit rays, so any camera model of [CameraParameter](https://github.com/ry-yoshida-dev/CameraParameter) works, including fisheye lenses. Results are deterministic for a given seed.

The pipeline is built on [SampleConsensus](https://github.com/ry-yoshida-dev/SampleConsensus), [MultiViewGeometry](https://github.com/ry-yoshida-dev/MultiViewGeometry), [ViewGraph](https://github.com/ry-yoshida-dev/ViewGraph), and [BundleAdjustment](https://github.com/ry-yoshida-dev/BundleAdjustment). Each choice of algorithm is one enum, set through the parameters of its stage:

| Enum | Members (default first) | Set in |
|---|---|---|
| `RelativePoseMethod` | `FIVE_POINT` (Nistér), `EIGHT_POINT` | `TwoViewParameters` |
| `HomographyDistance` (MultiViewGeometry) | `SAMPSON`, `TRANSFER` | `TwoViewParameters` |
| `HomographyDecompositionMethod` (MultiViewGeometry) | `FAUGERAS`, `MALIS_VARGAS` | `TwoViewParameters` |
| `ConsensusEvaluator` | `MAGSAC_PLUS_PLUS`, `MSAC`, `RANSAC`, `LMEDS` | `ConsensusParameters` |
| `ConsensusSampling` | `PROSAC` (by match score or track support), `UNIFORM` | `ConsensusParameters` |
| `InitialPairMethod` | `WEIGHTED_INLIERS` (inliers weighted by triangulation angle), `MOST_CONNECTED_IMAGE` | `InitializationParameters` |
| `NextViewMethod` | `VISIBILITY_PYRAMID` (COLMAP's score), `VISIBLE_POINT_COUNT`, `VISIBLE_POINT_RATIO` | `NextViewParameters` |
| `P3PMethod` (MultiViewGeometry) | `LAMBDA_TWIST`, `GRUNERT` | `RegistrationParameters` |
| `TriangulationMethod` (MultiViewGeometry) | `OPTIMAL_ANGULAR`, `INVERSE_DEPTH_WEIGHTED_MIDPOINT`, `MIDPOINT` | `TwoViewParameters`, `TriangulationParameters` |

The mapper is one implementation of `Mapper`, chosen by the type of `StructureFromMotionParameters.mapper`; `IncrementalMapperParameters` holds the settings of each of its components, with COLMAP's defaults.

Accuracy on synthetic scenes with 0.5 px noise and 20 % wrong matches unless stated, with default parameters and a focal length refined from the data. Errors are measured after a similarity alignment of the centers and points to the truth; center and point errors are relative to the extent of the cameras.

| Scene | Registered | Max rotation error | Max center error | Median point error | Mean reprojection error |
|---|---|---|---|---|---|
| Orbit, 16 images | 16 / 16 | 0.028° | 4.4e-4 | 3.2e-4 | 0.60 px |
| Orbit, planar points | 16 / 16 | 0.022° | 3.7e-4 | 3.1e-4 | 0.59 px |
| Forward motion, 20 images | 20 / 20 | 0.027° | 1.5e-3 | 1.7e-3 | 0.59 px |
| Forward motion, planar points, 20 images | 20 / 20 | 0.021° | 6.4e-4 | 1.8e-3 | 0.59 px |
| Radial-tangential lens | 16 / 16 | 0.028° | 5.5e-4 | 3.4e-4 | 0.59 px |
| Fisheye, 50 % wrong matches, 1 px noise | 16 / 16 | 0.126° | 2.0e-3 | 1.4e-3 | 1.19 px |
| 3 disconnected components | 3 models of 8 | 0.030° | 5.6e-4 | 4.8e-4 | 0.57 px |

Time in seconds on orbits with 25 points per image, every point seen by every image, with two BLAS threads; bundle adjustment dominates as the observations grow with the square of the images:

| Images | Pairs | Observations | Two-view | Bundle adjustment | Other | Total |
|---|---|---|---|---|---|---|
| 25 | 100 | 15.6k | 1.9 | 1.6 | 0.4 | 3.8 |
| 50 | 200 | 62k | 5.8 | 8.8 | 1.5 | 16.1 |
| 100 | 400 | 249k | 21.3 | 58.3 | 10.6 | 90.2 |

The essential matrix uses three iterative re-fits as the local and final optimizers of sample consensus instead of LO+: on the scenes above it gives the same inliers within 1 %, the same pair rotations within 0.001°, and the same models, in about half the two-view time (pair rotation errors against the truth):

| Scene | Optimizers | Two-view time | Mean pair rotation error | Max model rotation error |
|---|---|---|---|---|
| Orbit, 24 images | Iterative re-fit (3) / (3) | 1.80 s | 0.0391° | 0.025° |
| Orbit, 24 images | LO+ / iterative re-fit (10) | 3.14 s | 0.0391° | 0.025° |
| Orbit, 24 images | LO+ / LO+ | 3.57 s | 0.0396° | 0.025° |
| Forward motion, planar points | Iterative re-fit (3) / (3) | 1.35 s | 0.0170° | 0.021° |
| Forward motion, planar points | LO+ / LO+ | 2.88 s | 0.0164° | 0.021° |
| Fisheye, 50 % wrong matches | Iterative re-fit (3) / (3) | 1.13 s | 0.2762° | 0.126° |
| Fisheye, 50 % wrong matches | LO+ / LO+ | 2.36 s | 0.2909° | 0.126° |

## Installation

```bash
pip install git+https://github.com/ry-yoshida-dev/StructureFromMotion.git
```

## Usage

```python
import numpy as np
from camera_parameter import PinholeCameraModel, PixelOrigin, SingleIntrinsic
from view_graph import ImagePair, ViewGraph

from structure_from_motion import (
    ImageFeatures,
    MatchedImages,
    StructureFromMotionPipeline,
)

# A synthetic scene: 12 cameras on a circle around 300 points.
generator = np.random.default_rng(0)
points = generator.uniform(-2.0, 2.0, (300, 3))
angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
centers = np.stack([7.0 * np.cos(angles), 7.0 * np.sin(angles), np.ones(12)], axis=1)
forward = -centers / np.linalg.norm(centers, axis=1, keepdims=True)
right = np.cross(forward, [0.0, 0.0, 1.0])
right /= np.linalg.norm(right, axis=1, keepdims=True)
rotations = np.stack([right, np.cross(forward, right), forward], axis=1)

intrinsic = SingleIntrinsic(
    camera_model=PinholeCameraModel.create(fx=700.0, fy=700.0, cx=512.0, cy=384.0),
    image_size=np.array([1024, 768]),
    pixel_origin=PixelOrigin.CENTER,
)
images = []
for rotation, center in zip(rotations, centers, strict=True):
    projected = intrinsic.project((points - center) @ rotation.T)
    noise = generator.normal(0.0, 0.5, (len(points), 2))
    images.append(ImageFeatures(intrinsic_index=0, keypoints=projected.pixels + noise))

# Keypoint k of every image sees point k; match each image with its next two.
pairs = [
    ImagePair(i, (i + step) % 12, np.repeat(np.arange(300)[:, None], 2, axis=1), None)
    for i in range(12)
    for step in (1, 2)
]
matched = MatchedImages(
    intrinsics=[intrinsic], images=images, matches=ViewGraph(12, pairs)
)

result = StructureFromMotionPipeline().reconstruct(matched)
model = result.models[0]
print(result.registration_ratio)  # 1.0
print(model.point_count)  # 300
print(round(model.mean_reprojection_error, 1))  # 0.6
print(result.timings.total > 0.0)  # True
```

Each model holds its intrinsics, world-to-camera poses, points, and observations; `model.bundle_adjustment_problem()` returns it as a BundleAdjustment problem for further refinement or covariances.
