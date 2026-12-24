from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray
from camera_parameter import CameraModel


@dataclass(frozen=True)
class IntrinsicRefinement:
    """
    Which camera model parameters bundle adjustment refines, and when.

    Parameters
    ----------
    is_focal_length_refined : bool, default True
        Whether ``fx`` and ``fy`` are refined, as in COLMAP.
    is_equal_focal_length_shared : bool, default True
        Whether ``fx`` and ``fy`` are refined as one focal length when they are
        equal, as for COLMAP's ``SIMPLE_*`` models: square pixels, the common case,
        and the one that keeps a scene seen at shallow angles, such as a plane,
        from trading one focal length for the depths. Unequal focal lengths are
        always refined separately.
    is_principal_point_refined : bool, default False
        Whether ``cx`` and ``cy`` are refined; poorly determined without a wide
        field of view, so fixed by default as in COLMAP.
    refined_extra_parameters : tuple[str, ...], default ()
        Names of the model's own parameters to refine, such as ``("k1", "k2")``;
        unused coefficients of a general model stay fixed.
    minimum_image_count : int, default 5
        Fewest registered images of an intrinsic before it is refined, so that a
        few views cannot trade the focal length for the depths.
    is_refined_locally : bool, default False
        Whether local bundle adjustment refines intrinsics too, or only global
        adjustment.

    Raises
    ------
    ValueError
        If the minimum image count is not positive.
    """

    is_focal_length_refined: bool = True
    is_equal_focal_length_shared: bool = True
    is_principal_point_refined: bool = False
    refined_extra_parameters: tuple[str, ...] = ()
    minimum_image_count: int = 5
    is_refined_locally: bool = False

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_image_count < 1:
            raise ValueError(
                f"Invalid minimum image count: must be positive, got {self.minimum_image_count}."
            )

    @property
    def is_any_refined(self) -> bool:
        """Return whether any parameter is refined."""
        return (
            self.is_focal_length_refined
            or self.is_principal_point_refined
            or len(self.refined_extra_parameters) > 0
        )

    def mask(self, camera_model: CameraModel) -> BoolArray:
        """
        Return whether each parameter of ``camera_model`` is refined.

        Raises
        ------
        ValueError
            If a refined extra parameter is not a parameter of the model.
        """
        names = camera_model.parameter_names()
        for name in self.refined_extra_parameters:
            if name not in names[len(camera_model.LINEAR_PARAMETER_NAMES) :]:
                raise ValueError(
                    f"Invalid refined extra parameter {name!r}: {type(camera_model).__name__} has {names}."
                )
        refined = set(self.refined_extra_parameters)
        if self.is_focal_length_refined:
            refined |= {"fx", "fy"}
        if self.is_principal_point_refined:
            refined |= {"cx", "cy"}
        return np.array([name in refined for name in names], dtype=np.bool_)

    def tied_parameters(self, camera_model: CameraModel) -> tuple[tuple[int, ...], ...]:
        """
        Return the groups of parameters of ``camera_model`` refined as one unknown.

        Returns
        -------
        tuple[tuple[int, ...], ...]
            Indices in the order of ``parameter_names()``: ``fx`` with ``fy`` when the
            focal length is refined and shared and the two are equal, else none.
        """
        if not (self.is_focal_length_refined and self.is_equal_focal_length_shared):
            return ()
        if camera_model.fx != camera_model.fy:
            return ()
        names = camera_model.parameter_names()
        return ((names.index("fx"), names.index("fy")),)
