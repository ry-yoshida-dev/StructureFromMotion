from __future__ import annotations

import math
from dataclasses import dataclass

from multi_view_geometry import TriangulationMethod


@dataclass(frozen=True)
class TriangulationParameters:
    """
    Settings of the creation and continuation of points.

    Errors are reprojection errors in pixels throughout. COLMAP's
    ``IncrementalTriangulator`` instead creates and continues points by the angle
    between a ray and its point (``create_max_angle_error`` and
    ``continue_max_angle_error``, 2 degrees, and ``re_max_angle_error``, 5
    degrees) and completes and merges them by reprojection error (4 pixels);
    the pixel thresholds here are tighter, and the observation filter applies 4
    pixels to every point after adjustment either way.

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
        COLMAP's ``complete_max_reproj_error`` and ``merge_max_reproj_error``.
    retriangulation_max_error_pixels : float, default 8.0
        Largest reprojection error when the tracks of under-reconstructed pairs
        are triangulated again, relaxed like COLMAP's ``re_max_angle_error``.
    retriangulation_minimum_ratio : float, default 0.2
        Fraction of the matches of a registered pair that must join points for the
        pair to count as reconstructed, COLMAP's ``re_min_ratio``.
    retriangulation_max_trial_count : int, default 1
        Re-triangulations of a pair per model, COLMAP's ``re_max_trials``.
    minimum_triangulation_angle : float, default radians(1.5)
        Smallest angle between two rays of a new point, COLMAP's ``min_angle``.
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
    retriangulation_minimum_ratio: float = 0.2
    retriangulation_max_trial_count: int = 1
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
            ("retriangulation max trial count", self.retriangulation_max_trial_count),
        ):
            if count < 0:
                raise ValueError(f"Invalid {name}: must not be negative, got {count}.")
        if not 0.0 <= self.retriangulation_minimum_ratio <= 1.0:
            raise ValueError(
                f"Invalid retriangulation minimum ratio: must lie in [0, 1], got {self.retriangulation_minimum_ratio}."
            )
