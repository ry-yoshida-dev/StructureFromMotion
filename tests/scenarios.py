from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from camera_parameter import PinholeCameraModel, PixelOrigin, SingleIntrinsic
from view_graph import ImagePair, ViewGraph

from structure_from_motion import ImageFeatures, MatchedImages

from .camera_layout import CameraLayout
from .lens import Lens
from .point_layout import PointLayout
from .scene_generator import SceneGenerator


@dataclass(frozen=True)
class Scenario:
    """A synthetic scene and the accuracy its reconstruction must reach."""

    generator: SceneGenerator
    max_rotation_error_degrees: float
    max_center_error: float
    max_reprojection_error: float


SCENARIOS = {
    "orbit": Scenario(SceneGenerator(image_count=16, point_count=400), 0.1, 2e-3, 0.8),
    "orbit_planar": Scenario(
        SceneGenerator(image_count=16, point_count=400, point_layout=PointLayout.PLANE),
        0.1,
        2e-3,
        0.8,
    ),
    "forward_motion": Scenario(
        SceneGenerator(
            image_count=20, point_count=400, camera_layout=CameraLayout.FORWARD_MOTION
        ),
        0.1,
        3e-3,
        0.8,
    ),
    "forward_motion_planar": Scenario(
        SceneGenerator(
            image_count=20,
            point_count=400,
            camera_layout=CameraLayout.FORWARD_MOTION,
            point_layout=PointLayout.PLANE,
        ),
        0.1,
        3e-3,
        0.8,
    ),
    "radial_tangential": Scenario(
        SceneGenerator(image_count=16, point_count=400, lens=Lens.RADIAL_TANGENTIAL),
        0.15,
        2e-3,
        0.8,
    ),
    "fisheye_noisy_outliers": Scenario(
        SceneGenerator(
            image_count=16,
            point_count=400,
            lens=Lens.FISHEYE,
            noise_pixels=1.0,
            outlier_ratio=0.5,
        ),
        0.3,
        5e-3,
        1.5,
    ),
}


def degenerate_inputs() -> dict[str, MatchedImages]:
    intrinsic = SingleIntrinsic(
        camera_model=PinholeCameraModel.create(fx=700.0, fy=700.0, cx=512.0, cy=384.0),
        image_size=np.array([1024, 768]),
        pixel_origin=PixelOrigin.CENTER,
    )
    generator = np.random.default_rng(0)
    keypoints = generator.uniform(0.0, 700.0, (100, 2))
    empty = np.zeros((0, 2))
    identity = np.stack([np.arange(100)] * 2, axis=1)

    def images(
        features: list[ImageFeatures], pairs: list[ImagePair[None]]
    ) -> MatchedImages:
        return MatchedImages(
            intrinsics=[intrinsic],
            images=features,
            matches=ViewGraph(len(features), pairs),
        )

    return {
        "no_image": images([], []),
        "one_image": images([ImageFeatures(0, keypoints)], []),
        "no_keypoints": images(
            [ImageFeatures(0, empty), ImageFeatures(0, empty)],
            [ImagePair(0, 1, np.zeros((0, 2), dtype=np.int64), None)],
        ),
        "random_matches": images(
            [
                ImageFeatures(0, keypoints),
                ImageFeatures(0, generator.uniform(0.0, 700.0, (100, 2))),
            ],
            [
                ImagePair(
                    0,
                    1,
                    np.stack([np.arange(100), generator.permutation(100)], 1),
                    None,
                )
            ],
        ),
        "zero_baseline": images(
            [ImageFeatures(0, keypoints) for _ in range(3)],
            [ImagePair(0, 1, identity, None), ImagePair(1, 2, identity, None)],
        ),
        "one_repeated_match": images(
            [ImageFeatures(0, keypoints), ImageFeatures(0, keypoints + 5.0)],
            [ImagePair(0, 1, np.zeros((40, 2), dtype=np.int64), None)],
        ),
    }
