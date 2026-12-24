from __future__ import annotations

from enum import Enum


class InitialPairMethod(Enum):
    """
    How the image pair that starts a model is chosen.

    Attributes
    ----------
    WEIGHTED_INLIERS : InitialPairMethod
        The pairs with the most inliers, discounted when their median
        triangulation angle is small. The default: it starts from a wide,
        well-supported baseline, which gives accurate first points.
    MOST_CONNECTED_IMAGE : InitialPairMethod
        COLMAP's classic choice: the image with the most track observations and
        its partner with the most inliers. Starts in the densest part of the
        graph, but may pick a short baseline.
    """

    WEIGHTED_INLIERS = "weighted_inliers"
    MOST_CONNECTED_IMAGE = "most_connected_image"
