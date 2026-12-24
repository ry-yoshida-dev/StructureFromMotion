from __future__ import annotations

from enum import Enum


class TwoViewConfiguration(Enum):
    """
    What the verified matches of an image pair determine.

    Attributes
    ----------
    CALIBRATED : TwoViewConfiguration
        A relative pose with a baseline: the matches fit an essential matrix and
        triangulate. The pair can initialize a reconstruction.
    PANORAMIC : TwoViewConfiguration
        The matches fit an essential matrix, but a rotation alone explains nearly
        all of them: the baseline is too small for the translation and the
        depths. The matches are still verified and join tracks.
    DEGENERATE : TwoViewConfiguration
        Too few matches fit any model. The pair is dropped.
    """

    CALIBRATED = "calibrated"
    PANORAMIC = "panoramic"
    DEGENERATE = "degenerate"

    @property
    def is_verified(self) -> bool:
        """
        Whether the inlier matches are geometrically verified.

        Returns
        -------
        bool
            ``False`` only for ``DEGENERATE``.
        """
        return self is not TwoViewConfiguration.DEGENERATE

    @property
    def is_translation_determined(self) -> bool:
        """
        Whether the relative pose determines the direction of the baseline.

        Returns
        -------
        bool
            ``True`` only for ``CALIBRATED``.
        """
        return self is TwoViewConfiguration.CALIBRATED
