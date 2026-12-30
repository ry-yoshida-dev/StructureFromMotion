from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from camera_parameter import CameraModel, SingleIntrinsic

from ..model import ModelState
from .parameters import FilterParameters


@dataclass(frozen=True)
class ImageFilter:
    """
    Deregister images that no longer hold in the model, as COLMAP's image filter does.

    An image is removed when it keeps fewer used observations than the minimum, or
    when its camera has bogus parameters after refinement: a focal length outside
    the ratio window of the largest image side, or an extra parameter, such as a
    distortion coefficient, beyond the bound. A model whose focal length collapsed
    or exploded, the sign of a wrong initialization, thereby loses its images.

    Parameters
    ----------
    parameters : FilterParameters, optional
        Thresholds of the checks.
    """

    parameters: FilterParameters = field(default_factory=FilterParameters)

    def filter(self, state: ModelState, is_final: bool) -> list[int]:
        """
        Deregister the registered images that fail the checks.

        Parameters
        ----------
        state : ModelState
            The model.
        is_final : bool
            Whether the model is finished; a growing model is filtered only from
            ``image_filter_start_count`` registered images on.

        Returns
        -------
        list[int]
            The deregistered images, ascending.
        """
        if not is_final and (
            state.registered_count < self.parameters.image_filter_start_count
        ):
            return []
        is_bogus = np.array(
            [self.is_bogus(intrinsic) for intrinsic in state.intrinsics],
            dtype=np.bool_,
        )
        image_intrinsics = state.graph.keypoints.image_intrinsics
        removed: list[int] = []
        # Removing an image removes the points that only it and one other image
        # saw, which may leave the other image with too few.
        while True:
            is_failed = state.is_registered & (
                is_bogus[image_intrinsics]
                | (
                    state.image_used_counts
                    < self.parameters.minimum_image_observation_count
                )
            )
            failed: list[int] = np.flatnonzero(is_failed).tolist()
            if not failed:
                return sorted(removed)
            for image in failed:
                state.deregister(image)
            removed.extend(failed)

    def is_bogus(self, intrinsic: SingleIntrinsic[CameraModel]) -> bool:
        """Return whether an intrinsic has a focal length or extra parameter out of bounds."""
        parameters = self.parameters
        model = intrinsic.camera_model
        side = float(np.max(np.asarray(intrinsic.image_size, dtype=np.float64)))
        focal_ratios = np.array([model.fx, model.fy], dtype=np.float64) / side
        values = np.asarray(model.parameters, dtype=np.float64)
        extra = values[len(model.LINEAR_PARAMETER_NAMES) :]
        is_focal_bogus = bool(
            np.any(np.less(focal_ratios, parameters.minimum_focal_length_ratio))
            or np.any(np.greater(focal_ratios, parameters.max_focal_length_ratio))
        )
        return is_focal_bogus or bool(
            np.any(np.greater(np.abs(extra), parameters.max_extra_parameter))
        )
