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
    is_focal_length_known : Sequence[bool] or None, default None
        Whether the focal length of each intrinsic is known, as from a
        calibration or reliable metadata, (K,); None means known for all.
        GLOMAP's ``has_prior_focal_length``: the global mapper calibrates the
        focal lengths that are not known from the view graph, holding the
        others, and accepts twice the angle error of points in cameras without
        one. Bundle adjustment refines every focal length either way, so mark a
        focal length unknown only when it may be far off, as when no metadata
        gave it: on a ring with short tracks whose true focal length was given,
        calibrating it anyway moved it to 697 pixels on the way and left the
        largest rotation error of the model 3 percent larger.

    Raises
    ------
    ValueError
        If there is no intrinsic, an image names a missing intrinsic, the graph
        does not have N images, a match indexes a missing keypoint, or the
        known focal lengths are not one flag per intrinsic.
    """

    intrinsics: Sequence[SingleIntrinsic[CameraModel]]
    images: Sequence[ImageFeatures]
    matches: ViewGraph[None]
    is_focal_length_known: Sequence[bool] | None = None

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
        is_known = (
            tuple(True for _ in intrinsics)
            if self.is_focal_length_known is None
            else tuple(bool(flag) for flag in self.is_focal_length_known)
        )
        if len(is_known) != len(intrinsics):
            raise ValueError(
                f"Invalid known focal lengths: must have {len(intrinsics)} flags, got {len(is_known)}."
            )
        object.__setattr__(self, "is_focal_length_known", is_known)
        object.__setattr__(self, "intrinsics", intrinsics)
        object.__setattr__(self, "images", images)

    @property
    def image_count(self) -> int:
        """Return the number of images N."""
        return len(self.images)
