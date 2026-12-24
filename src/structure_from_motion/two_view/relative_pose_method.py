from __future__ import annotations

from enum import Enum

from multi_view_geometry import (
    EightPointRelativePoseSolver,
    EpipolarDistance,
    FivePointRelativePoseSolver,
    RelativePoseSolver,
)


class RelativePoseMethod(Enum):
    """
    Minimal solver of the relative pose of two calibrated views.

    Attributes
    ----------
    FIVE_POINT : RelativePoseMethod
        Nistér's five-point method: up to ten essential matrices from five
        correspondences. The default: the smallest samples, so the fewest
        iterations under outliers, and its samples stay solvable when the points
        lie on a plane. Even so, a plane leaves the essential matrix ambiguous,
        so planar pairs take their pose from the homography instead (see
        ``TwoViewConfiguration.PLANAR``).
    EIGHT_POINT : RelativePoseMethod
        The linear eight-point method projected onto the essential matrices. One
        model per sample but larger samples, whose linear system is degenerate
        when the points lie on a plane.
    """

    FIVE_POINT = "five_point"
    EIGHT_POINT = "eight_point"

    @property
    def sample_size(self) -> int:
        """
        Return the number of correspondences of a minimal sample.

        Returns
        -------
        int
            Five or eight.
        """
        match self:
            case RelativePoseMethod.FIVE_POINT:
                return 5
            case RelativePoseMethod.EIGHT_POINT:
                return 8

    def solver(self, distance: EpipolarDistance) -> RelativePoseSolver:
        """
        Return the solver of this method.

        Parameters
        ----------
        distance : EpipolarDistance
            Epipolar distance minimized by the solver's weighted refinement.
        """
        match self:
            case RelativePoseMethod.FIVE_POINT:
                return FivePointRelativePoseSolver(distance=distance)
            case RelativePoseMethod.EIGHT_POINT:
                return EightPointRelativePoseSolver(distance=distance)
