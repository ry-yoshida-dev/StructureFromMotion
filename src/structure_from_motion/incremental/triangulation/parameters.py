from __future__ import annotations

import math
from dataclasses import dataclass

from multi_view_geometry import TriangulationMethod


@dataclass(frozen=True)
class TriangulationParameters:
    """
    Settings of the creation and continuation of points.

    Parameters
    ----------
    method : TriangulationMethod, default TriangulationMethod.OPTIMAL_ANGULAR
        Triangulation of the rays of a track.
    iterations : int, default 3
        Re-weightings or Gauss-Newton steps of the method.
    creation_max_error_pixels : float, default 4.0
        Largest reprojection error of an observation of a new point.
    continuation_max_error_pixels : float, default 4.0
        Largest reprojection error of an observation added to an existing point,
        COLMAP's error to complete and merge tracks.
    retriangulation_max_error_pixels : float, default 8.0
        Largest reprojection error when tracks that failed are triangulated again
        after global adjustment, relaxed as in COLMAP.
    minimum_triangulation_angle : float, default radians(1.5)
        Smallest angle between two rays of a new point, as in COLMAP.
    trimming_rounds : int, default 2
        Rounds that drop the outlying observations of a track and triangulate it
        again: all outliers when two inliers remain, otherwise the worst one.

    Raises
    ------
    ValueError
        If a threshold is not positive and finite or a count is negative.
    """

    method: TriangulationMethod = TriangulationMethod.OPTIMAL_ANGULAR
    iterations: int = 3
    creation_max_error_pixels: float = 4.0
    continuation_max_error_pixels: float = 4.0
    retriangulation_max_error_pixels: float = 8.0
    minimum_triangulation_angle: float = math.radians(1.5)
    trimming_rounds: int = 2

    def __post_init__(self) -> None:
        """Validate the settings."""
        for name, value in (
            ("creation max error pixels", self.creation_max_error_pixels),
            ("continuation max error pixels", self.continuation_max_error_pixels),
            ("retriangulation max error pixels", self.retriangulation_max_error_pixels),
            ("minimum triangulation angle", self.minimum_triangulation_angle),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(
                    f"Invalid {name}: must be positive and finite, got {value}."
                )
        for name, count in (
            ("iterations", self.iterations),
            ("trimming rounds", self.trimming_rounds),
        ):
            if count < 0:
                raise ValueError(f"Invalid {name}: must not be negative, got {count}.")
