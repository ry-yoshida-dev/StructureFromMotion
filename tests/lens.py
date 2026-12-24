from __future__ import annotations

from enum import Enum

import numpy as np
from camera_parameter import (
    CameraModel,
    KannalaBrandtCameraModel,
    PinholeCameraModel,
    PixelOrigin,
    RadialTangentialCameraModel,
    SingleIntrinsic,
)

WIDTH = 1024
HEIGHT = 768


class Lens(Enum):
    """Camera model of a synthetic scene."""

    PINHOLE = "pinhole"
    """Perspective projection without distortion."""
    RADIAL_TANGENTIAL = "radial_tangential"
    """OpenCV's barrel distortion."""
    FISHEYE = "fisheye"
    """Kannala-Brandt equidistant fisheye with distortion."""

    def intrinsic(self, focal_length: float = 700.0) -> SingleIntrinsic[CameraModel]:
        """Return an intrinsic of this lens for 1024 x 768 images."""
        model: CameraModel
        match self:
            case Lens.PINHOLE:
                model = PinholeCameraModel.create(
                    fx=focal_length, fy=focal_length, cx=WIDTH / 2, cy=HEIGHT / 2
                )
            case Lens.RADIAL_TANGENTIAL:
                model = RadialTangentialCameraModel.create(
                    fx=focal_length,
                    fy=focal_length,
                    cx=WIDTH / 2,
                    cy=HEIGHT / 2,
                    k1=-0.15,
                    k2=0.03,
                    p1=0.001,
                )
            case Lens.FISHEYE:
                model = KannalaBrandtCameraModel.create(
                    fx=0.5 * focal_length,
                    fy=0.5 * focal_length,
                    cx=WIDTH / 2,
                    cy=HEIGHT / 2,
                    k1=0.02,
                    k2=-0.01,
                )
        return SingleIntrinsic(
            camera_model=model,
            image_size=np.array([WIDTH, HEIGHT]),
            pixel_origin=PixelOrigin.CENTER,
        )
