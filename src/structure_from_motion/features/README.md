# features

## Overview

The input of the pipeline: keypoints of each image, the cameras, and the putative matches, with flat tables of all keypoints.

## Components

| Component | Description |
|---|---|
| [image.py](image.py) | `ImageFeatures`: keypoints of one image, their camera, and optional covariances |
| [matched_images.py](matched_images.py) | `MatchedImages`: cameras, images, and the putative matches of image pairs |
| [keypoint_table.py](keypoint_table.py) | `KeypointTable`: every keypoint in one table, with covariances and rays |
| [angular_resolution.py](angular_resolution.py) | `AngularResolution`: radians per pixel of each camera, to turn pixel thresholds into angles |
