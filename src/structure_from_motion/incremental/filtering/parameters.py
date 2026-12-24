from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FilterParameters:
    """
    Checks that observations and points must keep passing after adjustment.

    Parameters
    ----------
    max_error_pixels : float, default 4.0
        Largest reprojection error of a used observation, as in COLMAP.
    minimum_triangulation_angle : float, default radians(1.5)
        Smallest largest angle between the rays of a point, as in COLMAP.

    Raises
    ------
    ValueError
        If a threshold is not positive and finite.
    """

    max_error_pixels: float = 4.0
    minimum_triangulation_angle: float = math.radians(1.5)

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("max error pixels", self.max_error_pixels),
            ("minimum triangulation angle", self.minimum_triangulation_angle),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
