from __future__ import annotations

from typing import cast

import numpy as np
from array_type import Float64Array, IndexArray, IntegerArray
from camera_parameter import EquirectangularCameraModel

from .state import ModelState


class ReprojectionErrors:
    """
    Exact reprojection errors in pixels through each image's camera model.

    A panorama continues at its opposite side, so its horizontal errors are taken
    the short way around: pixels on either side of the seam are close.
    """

    @staticmethod
    def compute(
        state: ModelState, observations: IndexArray, points: Float64Array
    ) -> Float64Array:
        """
        Return the reprojection errors of observations of given points.

        Parameters
        ----------
        state : ModelState
            Poses and intrinsics of the model.
        observations : IndexArray
            Observations with shape (M,).
        points : Float64Array
            World point of each observation, with shape (M, 3); NaN points give
            infinite errors.

        Returns
        -------
        Float64Array
            Distances in pixels between projected and observed keypoints, (M,),
            infinite where a point does not project validly, such as behind the
            camera.
        """
        table = state.graph.observations
        return ReprojectionErrors.compute_from_keypoints(
            state,
            table.image_indices[observations],
            table.keypoint_rows[observations],
            points,
        )

    @staticmethod
    def compute_from_keypoints(
        state: ModelState,
        images: IntegerArray,
        rows: IntegerArray,
        points: Float64Array,
    ) -> Float64Array:
        """
        Return the reprojection errors of keypoints of registered images to given points.

        Unlike :meth:`of`, the keypoints need not observe a track of the
        model's graph.

        Parameters
        ----------
        state : ModelState
            Poses and intrinsics of the model.
        images : IntegerArray
            Registered image of each keypoint, (M,).
        rows : IntegerArray
            Keypoint rows, (M,).
        points : Float64Array
            World point of each keypoint, (M, 3); NaN points give infinite
            errors.

        Returns
        -------
        Float64Array
            Distances in pixels, (M,), infinite where a point does not project
            validly.
        """
        keypoints = state.graph.keypoints
        camera_points = (
            cast(Float64Array, np.einsum("nij,nj->ni", state.rotations[images], points))
            + state.translations[images]
        )
        observed = keypoints.pixels[rows]
        errors = np.full(len(rows), np.inf)
        image_intrinsics = keypoints.image_intrinsics[images]
        for index, intrinsic in enumerate(state.intrinsics):
            members = np.flatnonzero(np.equal(image_intrinsics, index))
            if len(members) == 0:
                continue
            with np.errstate(invalid="ignore"):
                projected = intrinsic.project(camera_points[members])
            pixels = np.asarray(projected.pixels, dtype=np.float64)
            differences = pixels - observed[members]
            model = intrinsic.camera_model
            if isinstance(model, EquirectangularCameraModel):
                turn = 2.0 * np.pi * float(model.fx)
                differences[:, 0] -= turn * np.round(differences[:, 0] / turn)
            distances = np.linalg.norm(differences, axis=-1)
            errors[members] = np.where(
                np.asarray(projected.is_valid, dtype=np.bool_), distances, np.inf
            )
        return errors

    @staticmethod
    def compute_used(state: ModelState, observations: IndexArray) -> Float64Array:
        """Return the reprojection errors of observations of their tracks' points."""
        tracks = state.graph.observations.track_indices[observations]
        return ReprojectionErrors.compute(state, observations, state.points[tracks])
