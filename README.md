# StructureFromMotion

## Overview

Structure from motion, incremental in the manner of COLMAP or global in the manner of GLOMAP, on keypoints and putative matches from any feature matcher. Each matched pair is verified by both an essential matrix and a homography and classified as calibrated, planar, panoramic (a pure rotation), or degenerate; planar pairs take their pose from the decomposition of the homography, with its two-fold ambiguity resolved by the other pairs: the rotation loops of the view graph and, along chains without loops, the normal of the plane that consecutive pairs share; a planar pair that this evidence cannot resolve never starts a model, and panoramic pairs join tracks but never start a model either. The mapper grows each model from its best image pair: it registers the next best view by robust P3P, triangulates tracks, refines by local and global bundle adjustment with a shared focal length, and filters outlier observations as well as images whose camera turns bogus. The global mapper instead averages the relative rotations, joins the matches of the pairs that agree with them into tracks anew, positions all cameras and points at once from the rotated rays, refines by bundle adjustment, and triangulates the points anew from every verified pair whose matches agree with the result. Images that no track connects end up in separate models. Geometry works on unit rays, so any camera model of [CameraParameter](https://github.com/ry-yoshida-dev/CameraParameter) works, including fisheye lenses. Results are deterministic for the seed of `StructureFromMotionParameters`, which every consensus stage uses, and so does the random start of global positioning when it is chosen.

The pipeline is built on [SampleConsensus](https://github.com/ry-yoshida-dev/SampleConsensus), [MultiViewGeometry](https://github.com/ry-yoshida-dev/MultiViewGeometry), [ViewGraph](https://github.com/ry-yoshida-dev/ViewGraph), and [BundleAdjustment](https://github.com/ry-yoshida-dev/BundleAdjustment). Each choice of algorithm is one enum, set through the parameters of its stage:

| Enum | Members (default first) | Set in |
|---|---|---|
| `RelativePoseMethod` | `FIVE_POINT` (Nistér), `EIGHT_POINT` | `TwoViewParameters` |
| `HomographyDistance` (MultiViewGeometry) | `SAMPSON`, `TRANSFER` | `TwoViewParameters` |
| `HomographyDecompositionMethod` (MultiViewGeometry) | `FAUGERAS`, `MALIS_VARGAS` | `TwoViewParameters` |
| `PlanarResolutionMethod` | `LOOPS_AND_NORMALS`, `PLANE_NORMALS`, `ROTATION_LOOPS` | `PlanarAmbiguityResolver` of `TwoViewParameters` |
| `EvaluatorMethod` (SampleConsensus) | `MAGSAC_PLUS_PLUS`, `MSAC`, `RANSAC`, `LMEDS` | `ConsensusParameters` |
| `SamplerMethod` (SampleConsensus) | `PROSAC` (by match score or track support), `UNIFORM` | `ConsensusParameters` |
| `InitialPairMethod` | `WEIGHTED_INLIERS` (inliers weighted by triangulation angle), `MOST_CONNECTED_IMAGE` | `InitializationParameters` |
| `NextViewMethod` | `VISIBILITY_PYRAMID` (COLMAP's score), `VISIBLE_POINT_COUNT`, `VISIBLE_POINT_RATIO` | `NextViewParameters` |
| `P3PMethod` (MultiViewGeometry) | `LAMBDA_TWIST`, `GRUNERT` | `RegistrationParameters` |
| `TriangulationMethod` (MultiViewGeometry) | `OPTIMAL_ANGULAR`, `INVERSE_DEPTH_WEIGHTED_MIDPOINT`, `MIDPOINT` | `TwoViewParameters`, `TriangulationParameters` |
| `ParallelBackend` | `SERIAL`, `THREADS`, `PROCESSES` | `ParallelExecutor` of `TwoViewParameters` |
| `MapperMethod` | `INCREMENTAL`, `GLOBAL` | `StructureFromMotionParameters.mapper`, as `MapperMethod.GLOBAL.build()` |

The mapper is one implementation of `Mapper`, chosen by the type of `StructureFromMotionParameters.mapper`; `IncrementalMapperParameters` holds the settings of each component of the incremental mapper, with COLMAP's defaults, and `GlobalMapperParameters` those of the global mapper, with GLOMAP's.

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

Each model holds its intrinsics, world-to-camera poses, points, and observations; `model.bundle_adjustment_problem()` returns it as a BundleAdjustment problem for further refinement or covariances. To follow a long reconstruction, pass `reconstruct` a subclass of `StageTimer` whose `measure` sees every stage as it starts.
