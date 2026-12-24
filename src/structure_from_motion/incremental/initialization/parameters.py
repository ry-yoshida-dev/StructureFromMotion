from __future__ import annotations

import math
from dataclasses import dataclass

from .initial_pair_method import InitialPairMethod
from .initial_pair_selector import InitialPairSelector
from .initial_pair_selectors import (
    MostConnectedImageInitialPairSelector,
    WeightedInliersInitialPairSelector,
)


@dataclass(frozen=True)
class InitializationParameters:
    """
    Settings of the start of a model from an image pair, with COLMAP's defaults.

    Parameters
    ----------
    method : InitialPairMethod, default InitialPairMethod.WEIGHTED_INLIERS
        How candidate pairs are ordered.
    minimum_point_count : int, default 100
        Fewest points that the pair must triangulate after adjustment.
    minimum_triangulation_angle : float, default radians(16)
        Smallest median triangulation angle of those points.
    relaxation_count : int, default 2
        Times both minimums are halved when no pair starts the first model.
    max_trial_count : int, default 50
        Most candidate pairs tried for one model.
    max_rotation_loop_error : float, default radians(2)
        Largest median rotation error of the triangles a candidate pair closes
        in the view graph; pairs above it hold a wrong pose, such as the twisted
        solution of a planar scene, and are skipped.

    Raises
    ------
    ValueError
        If a count is out of range or the angle is not positive and finite.
    """

    method: InitialPairMethod = InitialPairMethod.WEIGHTED_INLIERS
    minimum_point_count: int = 100
    minimum_triangulation_angle: float = math.radians(16.0)
    relaxation_count: int = 2
    max_trial_count: int = 50
    max_rotation_loop_error: float = math.radians(2.0)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.minimum_point_count < 1:
            raise ValueError(
                f"Invalid minimum point count: must be positive, got {self.minimum_point_count}."
            )
        if not (
            math.isfinite(self.minimum_triangulation_angle)
            and self.minimum_triangulation_angle > 0.0
        ):
            raise ValueError(
                f"Invalid minimum triangulation angle: must be positive and finite, got {self.minimum_triangulation_angle}."
            )
        if self.relaxation_count < 0:
            raise ValueError(
                f"Invalid relaxation count: must not be negative, got {self.relaxation_count}."
            )
        if not (
            math.isfinite(self.max_rotation_loop_error)
            and self.max_rotation_loop_error > 0.0
        ):
            raise ValueError(
                f"Invalid max rotation loop error: must be positive and finite, got {self.max_rotation_loop_error}."
            )
        if self.max_trial_count < 1:
            raise ValueError(
                f"Invalid max trial count: must be positive, got {self.max_trial_count}."
            )

    def build_selector(self) -> InitialPairSelector:
        """Return the selector of the configured method."""
        match self.method:
            case InitialPairMethod.WEIGHTED_INLIERS:
                return WeightedInliersInitialPairSelector(
                    angle_scale=self.minimum_triangulation_angle
                )
            case InitialPairMethod.MOST_CONNECTED_IMAGE:
                return MostConnectedImageInitialPairSelector()

    def relaxed(self, level: int) -> tuple[int, float]:
        """
        Return the minimum point count and angle after ``level`` relaxations.

        Each relaxation halves both, as COLMAP does.
        """
        factor = 1 << level
        return (
            max(1, self.minimum_point_count // factor),
            self.minimum_triangulation_angle / factor,
        )
