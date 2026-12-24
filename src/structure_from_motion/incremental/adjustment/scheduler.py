from __future__ import annotations

from ..model import ModelState
from .parameters import AdjustmentParameters


class AdjustmentScheduler:
    """
    Decide when a growing model needs global bundle adjustment, as COLMAP does.

    Global adjustment is due once the registered images or the points have grown
    by a ratio, or by a count, since the last one.

    Parameters
    ----------
    parameters : AdjustmentParameters
        Growth ratios and frequencies.
    """

    def __init__(self, parameters: AdjustmentParameters) -> None:
        """Start as if a global adjustment had just run on an empty model."""
        self._parameters: AdjustmentParameters = parameters
        self._image_count: int = 0
        self._point_count: int = 0

    def is_global_due(self, state: ModelState) -> bool:
        """Return whether the model has grown enough for global adjustment."""
        parameters = self._parameters
        images = state.registered_count
        points = state.point_count
        return (
            images >= parameters.global_image_ratio * self._image_count
            or images - self._image_count >= parameters.global_image_frequency
            or points >= parameters.global_point_ratio * self._point_count
            or points - self._point_count >= parameters.global_point_frequency
        )

    def record_global(self, state: ModelState) -> None:
        """Remember the size of the model at a global adjustment."""
        self._image_count = state.registered_count
        self._point_count = state.point_count

    def has_grown(self, state: ModelState) -> bool:
        """Return whether images were registered since the last global adjustment."""
        return state.registered_count != self._image_count
