from __future__ import annotations

from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray, IntegerArray
from camera_parameter import CameraModel, SingleIntrinsic

from ...correspondence import CorrespondenceGraph
from ...features import AngularResolution


class ModelState:
    """
    The mutable state of one growing model, changed only by its transitions.

    Every track holds at most one point. An observation is used when it
    contributes to its track's point; a used observation always belongs to a
    registered image and a triangulated track, and every triangulated track has
    at least two used observations once filtering has run. Arrays are indexed by
    global image, track, and observation index, so every query is one
    vectorized expression. Read the arrays through the properties and change
    them only through the methods.

    Parameters
    ----------
    graph : CorrespondenceGraph
        Tracks, keypoints, and initial intrinsics.
    is_available : BoolArray
        Whether each image may join this model, (N,): images of earlier models
        may not.
    """

    def __init__(self, graph: CorrespondenceGraph, is_available: BoolArray) -> None:
        """Start an empty model."""
        observations = graph.observations
        image_count = graph.image_count
        self._graph: CorrespondenceGraph = graph
        self._intrinsics: list[SingleIntrinsic[CameraModel]] = list(graph.intrinsics)
        rays, is_valid = graph.keypoints.rays(
            self._intrinsics, observations.keypoint_rows, observations.image_indices
        )
        self._initial_rays: Float64Array = rays
        self._initial_is_ray_valid: BoolArray = is_valid
        self._rays: Float64Array = rays.copy()
        self._is_ray_valid: BoolArray = is_valid.copy()
        self._resolutions: Float64Array = AngularResolution.from_intrinsics(
            self._intrinsics
        )
        self._is_available: BoolArray = np.array(is_available, dtype=np.bool_)
        self._rotations: Float64Array = np.tile(np.eye(3), (image_count, 1, 1))
        self._translations: Float64Array = np.zeros((image_count, 3))
        self._is_registered: BoolArray = np.zeros(image_count, dtype=np.bool_)
        self._failures: IntegerArray = np.zeros(image_count, dtype=np.int64)
        self._is_filtered: BoolArray = np.zeros(image_count, dtype=np.bool_)
        self._registration_order: list[int] = []
        self._points: Float64Array = np.full((observations.track_count, 3), np.nan)
        self._is_triangulated: BoolArray = np.zeros(
            observations.track_count, dtype=np.bool_
        )
        self._is_used: BoolArray = np.zeros(observations.count, dtype=np.bool_)
        self._track_used_counts: IntegerArray = np.zeros(
            observations.track_count, dtype=np.int64
        )
        self._image_used_counts: IntegerArray = np.zeros(image_count, dtype=np.int64)
        self._image_visible_counts: IntegerArray = np.zeros(image_count, dtype=np.int64)
        self._point_count: int = 0
        self._retriangulation_trials: IntegerArray = np.zeros(
            graph.view_graph.pair_count, dtype=np.int64
        )

    @property
    def graph(self) -> CorrespondenceGraph:
        """Return the correspondence graph the model grows on."""
        return self._graph

    @property
    def intrinsics(self) -> list[SingleIntrinsic[CameraModel]]:
        """Return the current intrinsics of the model, (K,)."""
        return self._intrinsics

    @property
    def rays(self) -> Float64Array:
        """Return the unit ray of each observation in its camera frame, (O, 3)."""
        return self._rays

    @property
    def is_ray_valid(self) -> BoolArray:
        """Return whether each observation unprojects validly, (O,)."""
        return self._is_ray_valid

    @property
    def image_resolutions(self) -> Float64Array:
        """Return the angle in radians of one pixel of each image, (N,)."""
        return self._resolutions[self._graph.keypoints.image_intrinsics]

    def image_resolution(self, image: int) -> float:
        """Return the angle in radians of one pixel of ``image``."""
        intrinsic = cast(int, self._graph.keypoints.image_intrinsics[image])
        return cast(float, self._resolutions[intrinsic])

    @property
    def is_available(self) -> BoolArray:
        """Return whether each image may join the model, (N,)."""
        return self._is_available

    @property
    def rotations(self) -> Float64Array:
        """Return the world-to-camera rotation of each image, (N, 3, 3)."""
        return self._rotations

    @property
    def translations(self) -> Float64Array:
        """Return the world-to-camera translation of each image, (N, 3)."""
        return self._translations

    @property
    def camera_centers(self) -> Float64Array:
        """Return the camera center of each image, ``-R.T @ t``, (N, 3)."""
        return cast(
            Float64Array,
            -np.einsum("nji,nj->ni", self._rotations, self._translations),
        )

    @property
    def is_registered(self) -> BoolArray:
        """Return whether each image is registered, (N,)."""
        return self._is_registered

    @property
    def registration_failures(self) -> IntegerArray:
        """Return the number of failed registrations of each image, (N,)."""
        return self._failures

    @property
    def is_filtered(self) -> BoolArray:
        """Whether each image was deregistered from this model, (N,)."""
        return self._is_filtered

    @property
    def registration_order(self) -> list[int]:
        """Return the registered images in the order they were registered."""
        return list(self._registration_order)

    @property
    def registered_count(self) -> int:
        """Return the number of registered images."""
        return len(self._registration_order)

    @property
    def points(self) -> Float64Array:
        """Return the point of each track, NaN where untriangulated, (T, 3)."""
        return self._points

    @property
    def is_triangulated(self) -> BoolArray:
        """Return whether each track has a point, (T,)."""
        return self._is_triangulated

    @property
    def point_count(self) -> int:
        """Return the number of triangulated tracks."""
        return self._point_count

    @property
    def is_used(self) -> BoolArray:
        """Return whether each observation contributes to its point, (O,)."""
        return self._is_used

    @property
    def used_counts(self) -> IntegerArray:
        """Return the number of used observations of each track, (T,)."""
        return self._track_used_counts

    @property
    def image_used_counts(self) -> IntegerArray:
        """Return the number of used observations of each image, (N,)."""
        return self._image_used_counts

    @property
    def visible_counts(self) -> IntegerArray:
        """
        Return the number of observations of each image that see a point, (N,).

        An observation sees a point when its track is triangulated and its ray is
        valid, whether or not it is used. Kept up to date by the transitions, so
        that ranking the next images costs nothing per registration.
        """
        return self._image_visible_counts

    @property
    def retriangulation_trials(self) -> IntegerArray:
        """Return how often each pair of the view graph was re-triangulated, (P,)."""
        return self._retriangulation_trials

    def record_retriangulation(self, pairs: IntegerArray) -> None:
        """Count a re-triangulation of each pair of ``pairs``."""
        self._retriangulation_trials[pairs] += 1

    def world_rays(self, observations: IndexArray) -> tuple[Float64Array, Float64Array]:
        """
        Return the rays of observations in the world frame.

        Returns
        -------
        tuple[Float64Array, Float64Array]
            Camera centers and unit directions, each with shape (M, 3).
        """
        images = self._graph.observations.image_indices[observations]
        rotations = self._rotations[images]
        centers = cast(
            Float64Array,
            -np.einsum("nji,nj->ni", rotations, self._translations[images]),
        )
        directions = cast(
            Float64Array, np.einsum("nji,nj->ni", rotations, self._rays[observations])
        )
        return (centers, directions)

    def register(
        self, image: int, rotation: Float64Array, translation: Float64Array
    ) -> None:
        """Register ``image`` with its world-to-camera pose."""
        self._rotations[image] = rotation
        self._translations[image] = translation
        self._is_registered[image] = True
        self._registration_order.append(image)

    def deregister(self, image: int) -> None:
        """
        Remove a registered image with its observations, as COLMAP does.

        Points left with fewer than two used observations are removed, and the
        image is marked as filtered so that it is not registered again.
        """
        observations = self._graph.observations
        own = observations.of_image(image)
        used = own[self._is_used[own]]
        self.discard(used)
        tracks = observations.track_indices[used]
        self.remove_points(tracks[self._track_used_counts[tracks] < 2])
        self._is_registered[image] = False
        self._is_filtered[image] = True
        self._registration_order.remove(image)
        self._rotations[image] = np.eye(3)
        self._translations[image] = 0.0

    def record_failure(self, image: int) -> None:
        """Count a failed registration of ``image``."""
        self._failures[image] += 1

    def set_poses(
        self, images: IntegerArray, rotations: Float64Array, translations: Float64Array
    ) -> None:
        """Replace the poses of registered images."""
        self._rotations[images] = rotations
        self._translations[images] = translations

    def add_points(
        self, tracks: IntegerArray, points: Float64Array, observations: IndexArray
    ) -> None:
        """Triangulate untriangulated ``tracks`` at ``points``, used by ``observations``."""
        table = self._graph.observations
        self._points[tracks] = points
        self._is_triangulated[tracks] = True
        self._point_count += len(tracks)
        seen = table.of_tracks(tracks)
        seen = seen[self._is_ray_valid[seen]]
        self._image_visible_counts += np.bincount(
            table.image_indices[seen], minlength=len(self._image_visible_counts)
        )
        self.use(observations)

    def set_points(self, tracks: IntegerArray, points: Float64Array) -> None:
        """Move the points of triangulated tracks."""
        self._points[tracks] = points

    def use(self, observations: IndexArray) -> None:
        """Let observations of triangulated tracks contribute to their points."""
        added = np.unique(observations[~self._is_used[observations]])
        self._is_used[added] = True
        self._count(added, 1)

    def discard(self, observations: IndexArray) -> None:
        """Stop observations from contributing to their points."""
        removed = np.unique(observations[self._is_used[observations]])
        self._is_used[removed] = False
        self._count(removed, -1)

    def remove_points(self, tracks: IntegerArray) -> None:
        """Remove the points of ``tracks`` together with their observations."""
        table = self._graph.observations
        tracks = np.unique(tracks[self._is_triangulated[tracks]])
        seen = table.of_tracks(tracks)
        self.discard(seen)
        seen = seen[self._is_ray_valid[seen]]
        self._image_visible_counts -= np.bincount(
            table.image_indices[seen], minlength=len(self._image_visible_counts)
        )
        self._is_triangulated[tracks] = False
        self._points[tracks] = np.nan
        self._point_count -= len(tracks)

    def set_intrinsic(
        self, index: int, intrinsic: SingleIntrinsic[CameraModel]
    ) -> None:
        """Replace an intrinsic and the rays of the observations that use it."""
        self._intrinsics[index] = intrinsic
        observations = self._graph.observations
        keypoints = self._graph.keypoints
        members = np.flatnonzero(
            np.equal(keypoints.image_intrinsics[observations.image_indices], index)
        )
        rays, is_valid = keypoints.rays(
            self._intrinsics,
            observations.keypoint_rows[members],
            observations.image_indices[members],
        )
        self._rays[members] = rays
        self._is_ray_valid[members] = is_valid
        self._resolutions = AngularResolution.from_intrinsics(self._intrinsics)
        self._recount_visible()

    def reset(self) -> None:
        """Remove every image and point and restore the intrinsics, keeping the failure counts."""
        self._intrinsics = list(self._graph.intrinsics)
        self._rays[:] = self._initial_rays
        self._is_ray_valid[:] = self._initial_is_ray_valid
        self._resolutions = AngularResolution.from_intrinsics(self._intrinsics)
        self._is_registered[:] = False
        self._is_filtered[:] = False
        self._registration_order.clear()
        self._rotations[:] = np.eye(3)
        self._translations[:] = 0.0
        self._points[:] = np.nan
        self._is_triangulated[:] = False
        self._is_used[:] = False
        self._track_used_counts[:] = 0
        self._image_used_counts[:] = 0
        self._image_visible_counts[:] = 0
        self._point_count = 0
        self._retriangulation_trials[:] = 0

    def _count(self, observations: IndexArray, step: int) -> None:
        # Add ``step`` to the used counts of the tracks and images of distinct observations.
        table = self._graph.observations
        np.add.at(self._track_used_counts, table.track_indices[observations], step)
        np.add.at(self._image_used_counts, table.image_indices[observations], step)

    def _recount_visible(self) -> None:
        # Count the visible observations of every image from scratch.
        table = self._graph.observations
        is_visible = self._is_triangulated[table.track_indices] & self._is_ray_valid
        self._image_visible_counts = np.bincount(
            table.image_indices[is_visible], minlength=len(self._image_visible_counts)
        )
