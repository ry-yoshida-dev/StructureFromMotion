from __future__ import annotations

from typing import cast

import numpy as np
from array_type import Float64Array, IndexArray

from .model_state import ModelState


class ReprojectionErrors:
    """Exact reprojection errors in pixels through each image's camera model."""

    @staticmethod
    def of(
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
        graph = state.graph
        images = graph.observations.image_indices[observations]
        camera_points = (
            cast(Float64Array, np.einsum("nij,nj->ni", state.rotations[images], points))
            + state.translations[images]
        )
        observed = graph.keypoints.pixels[
            graph.observations.keypoint_rows[observations]
        ]
        errors = np.full(len(observations), np.inf)
        image_intrinsics = graph.keypoints.image_intrinsics[images]
        for index, intrinsic in enumerate(state.intrinsics):
            members = np.flatnonzero(np.equal(image_intrinsics, index))
            if len(members) == 0:
                continue
            with np.errstate(invalid="ignore"):
                projected = intrinsic.project(camera_points[members])
            pixels = np.asarray(projected.pixels, dtype=np.float64)
            distances = np.linalg.norm(pixels - observed[members], axis=-1)
            errors[members] = np.where(
                np.asarray(projected.is_valid, dtype=np.bool_), distances, np.inf
            )
        return errors

    @staticmethod
    def of_used(state: ModelState, observations: IndexArray) -> Float64Array:
        """Return the reprojection errors of observations of their tracks' points."""
        tracks = state.graph.observations.track_indices[observations]
        return ReprojectionErrors.of(state, observations, state.points[tracks])
