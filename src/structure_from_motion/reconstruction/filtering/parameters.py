from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FilterParameters:
    """
    Checks that observations, points, and images must keep passing after adjustment.

    Parameters
    ----------
    max_error_pixels : float, default 4.0
        Largest reprojection error of a used observation, COLMAP's
        ``filter_max_reproj_error``.
    minimum_triangulation_angle : float, default radians(1.5)
        Smallest largest angle between the rays of a point, COLMAP's
        ``filter_min_tri_angle``.
    minimum_image_observation_count : int, default 1
        Fewest used observations of a registered image; COLMAP removes images
        without any.
    minimum_focal_length_ratio : float, default 0.1
        Smallest focal length of a camera over its largest image side, COLMAP's
        ``min_focal_length_ratio``.
    max_focal_length_ratio : float, default 10.0
        Largest focal length over the largest image side, COLMAP's
        ``max_focal_length_ratio``.
    max_extra_parameter : float, default 1.0
        Largest magnitude of a parameter of the camera model beyond the focal
        length and principal point, such as a distortion coefficient, COLMAP's
        ``max_extra_param``.
    image_filter_start_count : int, default 20
        Fewest registered images from which images are filtered while a model
        grows, since the intrinsics still change much before; COLMAP hard-codes
        this count as ``kMinNumFrames`` in ``IncrementalMapper::FilterFrames``.
        Unlike in COLMAP, a finished model is filtered regardless of its size, so
        that a small model grown from a wrong pose loses its images.

    Raises
    ------
    ValueError
        If a threshold is not positive and finite, a count is out of range, or
        the focal length ratios are not ordered.
    """

    max_error_pixels: float = 4.0
    minimum_triangulation_angle: float = math.radians(1.5)
    minimum_image_observation_count: int = 1
    minimum_focal_length_ratio: float = 0.1
    max_focal_length_ratio: float = 10.0
    max_extra_parameter: float = 1.0
    image_filter_start_count: int = 20

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("max error pixels", self.max_error_pixels),
            ("minimum triangulation angle", self.minimum_triangulation_angle),
            ("minimum focal length ratio", self.minimum_focal_length_ratio),
            ("max focal length ratio", self.max_focal_length_ratio),
            ("max extra parameter", self.max_extra_parameter),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        if self.minimum_image_observation_count < 1:
            raise ValueError(
                f"Invalid minimum image observation count: must be positive, got {self.minimum_image_observation_count}."
            )
        if self.image_filter_start_count < 0:
            raise ValueError(
                f"Invalid image filter start count: must not be negative, got {self.image_filter_start_count}."
            )
        if self.minimum_focal_length_ratio >= self.max_focal_length_ratio:
            raise ValueError(
                f"Invalid focal length ratios: the minimum {self.minimum_focal_length_ratio} must be below the maximum {self.max_focal_length_ratio}."
            )
