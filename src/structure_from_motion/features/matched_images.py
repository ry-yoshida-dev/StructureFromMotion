from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from camera_parameter import CameraModel, SingleIntrinsic
from view_graph import ViewGraph

from .image import ImageFeatures


@dataclass(frozen=True, eq=False)
class MatchedImages:
    """
    Images with their keypoints, the intrinsics of their cameras, and the matches.

    Keypoint detection and matching are left to the caller, so any detector and
    matcher works; the pairs carry keypoint indices only.

    Parameters
    ----------
    intrinsics : Sequence[SingleIntrinsic[CameraModel]]
        Intrinsics of the K physical cameras, of any camera model. They are the
        initial values when bundle adjustment refines them.
    images : Sequence[ImageFeatures]
        Keypoints of the N images.
    matches : ViewGraph[None]
        Putative keypoint matches of image pairs, optionally with match scores
        (higher is more reliable), before geometric verification.

    Raises
    ------
    ValueError
        If there is no intrinsic, an image names a missing intrinsic, the graph
        does not have N images, or a match indexes a missing keypoint.
    """

    intrinsics: Sequence[SingleIntrinsic[CameraModel]]
    images: Sequence[ImageFeatures]
    matches: ViewGraph[None]

    def __post_init__(self) -> None:
        """Validate the references between images, intrinsics, and matches."""
        intrinsics = tuple(self.intrinsics)
        images = tuple(self.images)
        if not intrinsics:
            raise ValueError("Invalid intrinsics: must have at least one.")
        for index, image in enumerate(images):
            if image.intrinsic_index >= len(intrinsics):
                raise ValueError(
                    f"Invalid image {index}: intrinsic {image.intrinsic_index} must lie in [0, {len(intrinsics)})."
                )
        if self.matches.image_count != len(images):
            raise ValueError(
                f"Invalid matches: must have {len(images)} images, got {self.matches.image_count}."
            )
        for index, pair in enumerate(self.matches.pairs):
            if pair.match_count == 0:
                continue
            largest = cast(list[int], np.max(pair.matches, axis=0).tolist())
            counts = (
                images[pair.first_image].keypoint_count,
                images[pair.second_image].keypoint_count,
            )
            if largest[0] >= counts[0] or largest[1] >= counts[1]:
                raise ValueError(
                    f"Invalid pair {index}: matches must index keypoints below {counts}."
                )
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "images", images)

    @property
    def image_count(self) -> int:
        """Return the number of images N."""
        return len(self.images)
