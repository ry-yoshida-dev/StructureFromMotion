from __future__ import annotations

from enum import Enum


class TwoViewConfiguration(Enum):
    """
    What the verified matches of an image pair determine, as COLMAP classifies them.

    Both an essential matrix and a homography are fitted to the matches; the
    configuration follows from their inlier counts and from the baseline of the
    homography.

    Attributes
    ----------
    CALIBRATED : TwoViewConfiguration
        The essential matrix explains clearly more matches than the homography: a
        relative pose with a baseline, from the essential matrix. The pair can
        initialize a reconstruction.
    PLANAR : TwoViewConfiguration
        The homography explains nearly all the inliers of the essential matrix
        and has a baseline: the matched points lie on a plane, where the
        essential matrix is ambiguous. The relative pose comes from the
        decomposition of the homography, up to the two-fold ambiguity of a plane
        seen in two views, which the other pairs resolve. The pair can initialize
        a reconstruction.
    PANORAMIC : TwoViewConfiguration
        The homography explains nearly all the inliers and its baseline is within
        the noise: a pure rotation, which determines neither the translation nor
        the depths. The matches are verified and join tracks, but the pair does
        not initialize a reconstruction.
    DEGENERATE : TwoViewConfiguration
        Too few matches fit either model. The pair is dropped.
    """

    CALIBRATED = "calibrated"
    PLANAR = "planar"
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
            ``True`` for ``CALIBRATED`` and ``PLANAR``.
        """
        return self in (TwoViewConfiguration.CALIBRATED, TwoViewConfiguration.PLANAR)
