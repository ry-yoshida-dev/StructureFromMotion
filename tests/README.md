# tests

## Overview

Pytest suite for the `structure_from_motion` package. Synthetic scenes with known poses and points cover orbits, forward motion, and aerial strips, volumes and planes, pinhole, distorted, and fisheye lenses, noise, wrong matches, and disconnected components; reconstructions are compared with the truth after similarity alignment.

## Components

| Component | Description |
|---|---|
| [conftest.py](conftest.py) | Shared scene and correspondence graph, and models registered at true poses |
| [scene_generator.py](scene_generator.py) | `SceneGenerator`: synthetic cameras, points, keypoints, and scored matches with outliers |
| [synthetic_scene.py](synthetic_scene.py) | `SyntheticScene`: matched images with their true poses and points |
| [camera_layout.py](camera_layout.py) | `CameraLayout`: orbit, forward motion, or aerial strip |
| [point_layout.py](point_layout.py) | `PointLayout`: volume or plane |
| [recording_stage_timer.py](recording_stage_timer.py) | `RecordingStageTimer`: a stage timer that records the stages as they start |
| [lens.py](lens.py) | `Lens`: pinhole, radial-tangential, or fisheye cameras |
| [axis_rotation.py](axis_rotation.py) | `AxisRotation`: rotations about a coordinate axis to perturb poses |
| [ring_scene.py](ring_scene.py) | `RingScene`: a ring of cameras with short tracks and a given focal length, or around a half-turn symmetric scene with wrong pairs |
| [pose_consistency.py](pose_consistency.py) | `PoseConsistency`: agreement of a model's rotations with the relative poses of its pairs |
| [scenarios.py](scenarios.py) | `Scenario`: the end-to-end scenes with the accuracy they must reach, shared by both mappers, and degenerate inputs |
| [accuracy.py](accuracy.py) | `Accuracy`: rotation, center, and point errors of a model aligned to the truth by MultiViewGeometry's similarity alignment |
| [test_features.py](test_features.py) | Input validation, keypoint tables, rays, and angular resolution |
| [test_consensus.py](test_consensus.py) | Evaluators, sampling, iteration caps, and runners of the consensus settings |
| [test_two_view.py](test_two_view.py) | Relative poses, inlier matches, calibrated, planar, panoramic, and degenerate configurations, and the resolution of planar ambiguities by loops and plane normals |
| [test_correspondence.py](test_correspondence.py) | Tracks, observation tables, and the choice of verified pairs |
| [test_next_view.py](test_next_view.py) | Next view scores against COLMAP's visibility pyramid, ranking, and failures |
| [test_triangulation.py](test_triangulation.py) | Creation, trimming, continuation, completion, and re-triangulation of tracks |
| [test_filtering.py](test_filtering.py) | Removal of moved points and narrow points |
| [test_adjustment.py](test_adjustment.py) | Intrinsic refinement masks and focal length ties, the global schedule, local images, and the gauge |
| [test_initialization.py](test_initialization.py) | Initial pair orders, rotation loops, trust in planar poses, relaxation, and the start of a model |
| [test_mapper.py](test_mapper.py) | End-to-end accuracy per scenario, components, determinism, alternative methods, focal refinement, and the result, also saved and copied |
| [test_global_mapping.py](test_global_mapping.py) | Global mapping: accuracy per scenario, components, degenerate inputs, GLOMAP's defaults, rotation filtering, trusted pairs and planar pairs resolved by the rotations, tracks joined anew against a wrong pair, a loop cut by rotation averaging closed again by the re-triangulation from every pair, view graph calibration of a wrong focal length, the angle filter of the start of a model, and the subsampling of long tracks |
