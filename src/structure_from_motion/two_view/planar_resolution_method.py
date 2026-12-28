from __future__ import annotations

from enum import Enum


class PlanarResolutionMethod(Enum):
    """
    Which evidence of the view graph chooses between the two poses of a planar pair.

    Attributes
    ----------
    LOOPS_AND_NORMALS : PlanarResolutionMethod
        Both the rotation loops and the plane normals, pooled. The default: it
        resolves chains of planar pairs, which close no loop, and keeps the loops
        of the pairs whose neighbors see other planes.
    PLANE_NORMALS : PlanarResolutionMethod
        The normal of the plane, transported into the image a pair shares with
        another planar pair seeing the same plane (see
        :class:`PlaneNormalPlanarConsistencyScorer`); three views suffice.
    ROTATION_LOOPS : PlanarResolutionMethod
        The triangles of the view graph through the pair (see
        :class:`RotationLoopPlanarConsistencyScorer`); a chain without loops stays
        unresolved.
    """

    LOOPS_AND_NORMALS = "loops_and_normals"
    PLANE_NORMALS = "plane_normals"
    ROTATION_LOOPS = "rotation_loops"
