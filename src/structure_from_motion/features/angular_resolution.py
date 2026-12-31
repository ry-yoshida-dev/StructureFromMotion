from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from array_type import Float64Array
from camera_parameter import CameraModel, SingleIntrinsic


class AngularResolution:
    """Angle subtended by one pixel, which turns pixel thresholds into angles."""

    @staticmethod
    def from_intrinsics(
        intrinsics: Sequence[SingleIntrinsic[CameraModel]],
    ) -> Float64Array:
        """
        Return the angle in radians of one pixel of each intrinsic, with shape (K,).

        It is the inverse of the mean focal length, exact at the principal point
        of a perspective camera and of the angle-linear fisheye and panoramic
        models.
        """
        focal_lengths = np.array(
            [
                0.5
                * (float(intrinsic.camera_model.fx) + float(intrinsic.camera_model.fy))
                for intrinsic in intrinsics
            ],
            dtype=np.float64,
        )
        return 1.0 / focal_lengths
