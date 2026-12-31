from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from camera_parameter import CameraModel, SingleIntrinsic

from .matched_images import MatchedImages


@dataclass(frozen=True, eq=False)
class KeypointTable:
    """
    The keypoints of all images in one table, addressed by row.

    The keypoint ``k`` of image ``i`` is the row ``offsets[i] + k``, so per-image
    lookups of any number of keypoints are one gather.

    Attributes
    ----------
    offsets : IntegerArray
        First row of each image, with shape (N + 1,).
    pixels : Float64Array
        Keypoint pixels with shape (R, 2).
    covariances : Float64Array
        Pixel covariance of each keypoint with shape (R, 2, 2).
    image_intrinsics : IntegerArray
        Intrinsic of each image, with shape (N,).
    """

    offsets: IntegerArray
    pixels: Float64Array
    covariances: Float64Array
    image_intrinsics: IntegerArray

    @classmethod
    def from_images(
        cls, images: MatchedImages, standard_deviation: float
    ) -> KeypointTable:
        """
        Stack the keypoints of ``images``.

        Parameters
        ----------
        images : MatchedImages
            Images with their keypoints.
        standard_deviation : float
            Pixel standard deviation of keypoints without their own covariances.

        Raises
        ------
        ValueError
            If the standard deviation is not positive and finite.
        """
        if not (np.isfinite(standard_deviation) and standard_deviation > 0.0):
            raise ValueError(
                f"Invalid standard deviation: must be positive and finite, got {standard_deviation}."
            )
        counts = np.array(
            [image.keypoint_count for image in images.images], dtype=np.int64
        )
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(counts)
        pixels = np.concatenate(
            [image.keypoints for image in images.images] + [np.empty((0, 2))]
        )
        default = np.eye(2) * standard_deviation**2
        covariances = np.concatenate(
            [
                image.keypoint_covariances
                if image.keypoint_covariances is not None
                else np.broadcast_to(default, (image.keypoint_count, 2, 2))
                for image in images.images
            ]
            + [np.empty((0, 2, 2))]
        )
        image_intrinsics = np.array(
            [image.intrinsic_index for image in images.images], dtype=np.int64
        )
        return cls(
            offsets=offsets,
            pixels=pixels,
            covariances=covariances,
            image_intrinsics=image_intrinsics,
        )

    @property
    def image_count(self) -> int:
        """Return the number of images N."""
        return len(self.image_intrinsics)

    def rows(
        self, image_indices: IntegerArray, keypoint_indices: IntegerArray
    ) -> IntegerArray:
        """Return the rows of keypoints given by image and keypoint index."""
        return self.offsets[image_indices] + keypoint_indices

    def rays(
        self,
        intrinsics: Sequence[SingleIntrinsic[CameraModel]],
        rows: IntegerArray,
        image_indices: IntegerArray,
    ) -> tuple[Float64Array, BoolArray]:
        """
        Unproject keypoints to unit rays in their camera frames.

        Parameters
        ----------
        intrinsics : Sequence[SingleIntrinsic[CameraModel]]
            Intrinsics, indexed like ``image_intrinsics``.
        rows : IntegerArray
            Rows of the keypoints, with shape (M,).
        image_indices : IntegerArray
            Image of each keypoint, with shape (M,).

        Returns
        -------
        tuple[Float64Array, BoolArray]
            Unit rays with shape (M, 3), and whether each pixel lies in the domain
            of its camera model, (M,). Invalid rays are set to +Z.
        """
        rays = np.zeros((len(rows), 3))
        rays[:, 2] = 1.0
        is_valid = np.zeros(len(rows), dtype=np.bool_)
        keypoint_intrinsics = self.image_intrinsics[image_indices]
        for index, intrinsic in enumerate(intrinsics):
            members = np.flatnonzero(np.equal(keypoint_intrinsics, index))
            if len(members) == 0:
                continue
            unprojected = intrinsic.unproject(self.pixels[rows[members]])
            is_member_valid = np.asarray(unprojected.is_valid, dtype=np.bool_)
            directions = np.asarray(unprojected.directions, dtype=np.float64)
            rays[members[is_member_valid]] = directions[is_member_valid]
            is_valid[members] = is_member_valid
        return (rays, is_valid)
