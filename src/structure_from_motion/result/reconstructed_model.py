from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import Float64Array, IntegerArray
from bundle_adjustment import Observations, Reconstruction
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    SingleExtrinsic,
    SingleIntrinsic,
)
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix


@dataclass(frozen=True, eq=False)
class ReconstructedModel:
    """
    One connected reconstruction: registered images, points, and observations.

    Poses map world points into right-handed camera frames (+Z forward, +X right,
    +Y down). The world frame and scale are an arbitrary similarity gauge that
    depends on the mapper: the incremental mapper starts from its initial pair,
    the first image at the origin and the baseline to the second image about
    one, which bundle adjustment then shifts; the global mapper keeps that of
    global positioning, the camera centers about centered at the origin with a
    root-mean-square distance of about one from it.
    Align a model to a reference by a similarity before comparing positions.

    Attributes
    ----------
    intrinsics : Sequence[SingleIntrinsic[CameraModel]]
        The K intrinsics after refinement, indexed like the input intrinsics.
    image_indices : IntegerArray
        Input indices of the R registered images, ascending, (R,).
    intrinsic_indices : IntegerArray
        Intrinsic of each registered image, (R,).
    rotations : Float64Array
        World-to-camera rotations, (R, 3, 3).
    translations : Float64Array
        World-to-camera translations, (R, 3).
    points : Float64Array
        World points, (P, 3).
    point_tracks : IntegerArray
        Track of each point in the correspondence graph, (P,).
    observation_images : IntegerArray
        Position in ``image_indices`` of the image of each observation, (Q,).
    observation_keypoints : IntegerArray
        Keypoint index of each observation in its image, (Q,).
    observation_points : IntegerArray
        Point of each observation, (Q,).
    observation_pixels : Float64Array
        Keypoint pixels of the observations, (Q, 2).
    observation_covariances : Float64Array
        Pixel covariances of the observations, (Q, 2, 2).
    reprojection_errors : Float64Array
        Reprojection error of each observation in pixels, (Q,).
    """

    intrinsics: Sequence[SingleIntrinsic[CameraModel]]
    image_indices: IntegerArray
    intrinsic_indices: IntegerArray
    rotations: Float64Array
    translations: Float64Array
    points: Float64Array
    point_tracks: IntegerArray
    observation_images: IntegerArray
    observation_keypoints: IntegerArray
    observation_points: IntegerArray
    observation_pixels: Float64Array
    observation_covariances: Float64Array
    reprojection_errors: Float64Array

    def __post_init__(self) -> None:
        """Store the intrinsics as a tuple and the arrays read-only."""
        object.__setattr__(self, "intrinsics", tuple(self.intrinsics))
        for array in (
            self.image_indices,
            self.intrinsic_indices,
            self.rotations,
            self.translations,
            self.points,
            self.point_tracks,
            self.observation_images,
            self.observation_keypoints,
            self.observation_points,
            self.observation_pixels,
            self.observation_covariances,
            self.reprojection_errors,
        ):
            array.setflags(write=False)

    @property
    def image_count(self) -> int:
        """Return the number of registered images R."""
        return len(self.image_indices)

    @property
    def point_count(self) -> int:
        """Return the number of points P."""
        return len(self.points)

    @property
    def observation_count(self) -> int:
        """Return the number of observations Q."""
        return len(self.observation_points)

    @property
    def camera_centers(self) -> Float64Array:
        """Return the camera centers ``-R.T @ t``, (R, 3)."""
        return cast(
            Float64Array,
            -np.einsum("nji,nj->ni", self.rotations, self.translations),
        )

    @property
    def track_lengths(self) -> IntegerArray:
        """Return the number of observations of each point, (P,)."""
        return np.bincount(self.observation_points, minlength=self.point_count)

    @property
    def mean_track_length(self) -> float:
        """Return the mean number of observations per point."""
        return self.observation_count / max(self.point_count, 1)

    @property
    def mean_reprojection_error(self) -> float:
        """Return the mean reprojection error in pixels."""
        if self.observation_count == 0:
            return 0.0
        return float(np.mean(self.reprojection_errors))

    def extrinsics(self) -> list[SingleExtrinsic[RotationMatrix]]:
        """Return the world-to-camera pose of each registered image."""
        rotations = cast(list[Float64Array], list(self.rotations))
        translations = cast(list[Float64Array], list(self.translations))
        return [
            SingleExtrinsic(
                rotation=SingleHandedRotation(
                    rotation=RotationMatrix(value=rotation),
                    coordinate_handedness=CoordinateHandedness.RIGHT,
                ),
                translation=translation,
            )
            for rotation, translation in zip(rotations, translations, strict=True)
        ]

    def bundle_adjustment_problem(
        self,
    ) -> tuple[Reconstruction[RotationMatrix], Observations]:
        """
        Return the model as a bundle adjustment problem.

        The scene and observations can be refined further or passed to
        ``BundleAdjuster.covariances`` for the uncertainty of every pose and point.
        """
        reconstruction = Reconstruction(
            intrinsics=self.intrinsics,
            extrinsics=self.extrinsics(),
            intrinsic_indices=self.intrinsic_indices,
            points=self.points,
        )
        observations = Observations(
            image_indices=self.observation_images,
            point_indices=self.observation_points,
            pixels=self.observation_pixels,
            covariances=self.observation_covariances,
        )
        return (reconstruction, observations)
