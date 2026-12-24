from __future__ import annotations

from enum import Enum


class NextViewMethod(Enum):
    """
    How the image to register next is chosen.

    Attributes
    ----------
    VISIBILITY_PYRAMID : NextViewMethod
        COLMAP's multi-resolution visibility pyramid: many points spread over
        the whole image score highest, which gives well-conditioned absolute
        poses. The default.
    VISIBLE_POINT_COUNT : NextViewMethod
        Most points of the model in view, ignoring where they lie in the image.
    VISIBLE_POINT_RATIO : NextViewMethod
        Largest fraction of the image's tracked keypoints already triangulated,
        favoring images whose tracks the model mostly explains.
    """

    VISIBILITY_PYRAMID = "visibility_pyramid"
    VISIBLE_POINT_COUNT = "visible_point_count"
    VISIBLE_POINT_RATIO = "visible_point_ratio"
