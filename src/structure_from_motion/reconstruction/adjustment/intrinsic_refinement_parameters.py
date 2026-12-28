from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from camera_parameter import CameraModel


@dataclass(frozen=True)
class IntrinsicRefinementParameters:
    """
    Which camera model parameters bundle adjustment refines, and when.

    Global adjustment refines the intrinsics that have enough registered images.
    Local adjustment refines an intrinsic only while every registered image of it
    is adjusted, as COLMAP does, so that a few images cannot pull the camera
    shared with the rest of the model.

    Parameters
    ----------
    is_focal_length_refined : bool, default True
        Whether ``fx`` and ``fy`` are refined, COLMAP's ``ba_refine_focal_length``.
    is_equal_focal_length_shared : bool, default True
        Whether ``fx`` and ``fy`` are refined as one focal length when they are
        equal, as for COLMAP's ``SIMPLE_*`` models: square pixels, the common case,
        and the one that keeps a scene seen at shallow angles, such as a plane,
        from trading one focal length for the depths. Unequal focal lengths are
        always refined separately.
    is_principal_point_refined : bool, default False
        Whether ``cx`` and ``cy`` are refined, COLMAP's
        ``ba_refine_principal_point``.
    refined_extra_parameters : tuple[str, ...] or None, default None
        Names of the model's own parameters to refine, such as ``("k1", "k2")``;
        None refines those that are not zero, COLMAP's ``ba_refine_extra_params``:
        COLMAP refines every parameter of the model chosen for a camera, and the
        parameters that a calibration leaves at zero mark the terms of a camera
        model family, such as the thin prism terms of OpenCV's full model, that
        the camera does not use. Refining all of them is degenerate.
    minimum_image_count : int, default 5
        Fewest registered images of an intrinsic before it is refined, so that a
        few views cannot trade the focal length for the depths. COLMAP has no such
        bound; 1 reproduces it.

    Raises
    ------
    ValueError
        If the minimum image count is not positive.
    """

    is_focal_length_refined: bool = True
    is_equal_focal_length_shared: bool = True
    is_principal_point_refined: bool = False
    refined_extra_parameters: tuple[str, ...] | None = None
    minimum_image_count: int = 5

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_image_count < 1:
            raise ValueError(
                f"Invalid minimum image count: must be positive, got {self.minimum_image_count}."
            )

    def fixed_parameters(self, camera_model: CameraModel) -> tuple[str, ...]:
        """
        Return the names of the parameters of ``camera_model`` that stay fixed.

        Raises
        ------
        ValueError
            If a refined extra parameter is not a parameter of the model.
        """
        names = camera_model.parameter_names()
        linear_count = len(camera_model.LINEAR_PARAMETER_NAMES)
        extra = names[linear_count:]
        if self.refined_extra_parameters is None:
            values = cast(list[float], np.asarray(camera_model.parameters).tolist())
            refined_extra = tuple(
                name
                for name, value in zip(extra, values[linear_count:], strict=True)
                if value != 0.0
            )
        else:
            refined_extra = self.refined_extra_parameters
        for name in refined_extra:
            if name not in extra:
                raise ValueError(
                    f"Invalid refined extra parameter {name!r}: {type(camera_model).__name__} has {names}."
                )
        refined = set(refined_extra)
        if self.is_focal_length_refined:
            refined |= {"fx", "fy"}
        if self.is_principal_point_refined:
            refined |= {"cx", "cy"}
        return tuple(name for name in names if name not in refined)

    def tied_parameters(self, camera_model: CameraModel) -> tuple[tuple[str, ...], ...]:
        """
        Return the groups of parameters of ``camera_model`` refined as one unknown.

        Returns
        -------
        tuple[tuple[str, ...], ...]
            ``("fx", "fy")`` when the focal length is refined and shared and the two
            are equal, else none.
        """
        if not (self.is_focal_length_refined and self.is_equal_focal_length_shared):
            return ()
        if camera_model.fx != camera_model.fy:
            return ()
        return (("fx", "fy"),)
