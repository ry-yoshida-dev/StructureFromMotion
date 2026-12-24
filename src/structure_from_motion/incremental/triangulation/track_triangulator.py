from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, IndexArray, IntegerArray
from multi_view_geometry import RayTriangulator, ViewRays

from ..state import ModelState, ReprojectionErrors
from .parameters import TriangulationParameters


@dataclass(frozen=True)
class TrackTriangulator:
    """
    Create points of tracks and extend existing points with new observations.

    All tracks of a call are triangulated at once by one batched
    :class:`RayTriangulator` call per round, and every observation is checked by
    its exact reprojection error in pixels.

    Parameters
    ----------
    parameters : TriangulationParameters, optional
        Thresholds and the triangulation method.
    """

    parameters: TriangulationParameters = field(default_factory=TriangulationParameters)

    @property
    def triangulator(self) -> RayTriangulator:
        """Return the batched triangulator of the configured method."""
        return RayTriangulator(
            method=self.parameters.method, iterations=self.parameters.iterations
        )

    def triangulate_image(self, state: ModelState, image: int) -> int:
        """
        Extend the points seen by a newly registered image and create new ones.

        Returns
        -------
        int
            Number of observations that became used.
        """
        observations = state.graph.observations.of_image(image)
        continued = self.continue_tracks(state, observations)
        tracks = state.graph.observations.track_indices[observations]
        created = self.create_points(
            state, tracks, self.parameters.creation_max_error_pixels
        )
        return continued + created

    def complete_tracks(self, state: ModelState) -> int:
        """
        Add every observation of a registered image that fits its point.

        Returns
        -------
        int
            Number of observations that became used.
        """
        return self.continue_tracks(
            state, np.arange(state.graph.observations.count, dtype=np.intp)
        )

    def retriangulate(self, state: ModelState) -> int:
        """
        Triangulate again every track without a point, with relaxed thresholds.

        Returns
        -------
        int
            Number of observations that became used.
        """
        tracks = np.flatnonzero(~state.is_triangulated)
        return self.create_points(
            state, tracks, self.parameters.retriangulation_max_error_pixels
        )

    def continue_tracks(self, state: ModelState, observations: IndexArray) -> int:
        """
        Use the observations among ``observations`` that fit existing points.

        Returns
        -------
        int
            Number of observations that became used.
        """
        table = state.graph.observations
        is_candidate = (
            state.is_registered[table.image_indices[observations]]
            & state.is_triangulated[table.track_indices[observations]]
            & ~state.is_used[observations]
            & state.is_ray_valid[observations]
        )
        candidates = observations[is_candidate]
        if len(candidates) == 0:
            return 0
        errors = ReprojectionErrors.of_used(state, candidates)
        accepted = candidates[errors <= self.parameters.continuation_max_error_pixels]
        state.use(accepted)
        return len(accepted)

    def create_points(
        self, state: ModelState, tracks: IntegerArray, max_error_pixels: float
    ) -> int:
        """
        Triangulate the untriangulated tracks among ``tracks``.

        A track is triangulated from its observations in registered images. A
        point is kept when it lies in front of its rays, at least two
        observations reproject within ``max_error_pixels``, and its largest
        triangulation angle reaches the minimum; tracks with outlying
        observations are trimmed and triangulated again.

        Returns
        -------
        int
            Number of observations that became used.
        """
        table = state.graph.observations
        is_track_candidate = np.zeros(table.track_count, dtype=np.bool_)
        is_track_candidate[tracks] = True
        is_track_candidate &= ~state.is_triangulated
        candidates = np.flatnonzero(
            is_track_candidate[table.track_indices]
            & state.is_registered[table.image_indices]
            & state.is_ray_valid
        )
        candidates = self._in_groups_of_two(candidates, table.track_indices)
        used = 0
        triangulator = self.triangulator
        for round_index in range(self.parameters.trimming_rounds + 1):
            if len(candidates) == 0:
                break
            track_ids, local = np.unique(
                table.track_indices[candidates], return_inverse=True
            )
            centers, directions = state.world_rays(candidates)
            triangulated = triangulator.triangulate(
                ViewRays(centers, directions), local, len(track_ids)
            )
            errors = ReprojectionErrors.of(
                state, candidates, triangulated.points[local]
            )
            is_inlier = np.less_equal(errors, max_error_pixels)
            sizes = np.bincount(local, minlength=len(track_ids))
            inlier_counts = np.bincount(local[is_inlier], minlength=len(track_ids))
            is_complete = np.equal(inlier_counts, sizes)
            is_wide = np.greater_equal(
                triangulated.triangulation_angles,
                self.parameters.minimum_triangulation_angle,
            )
            is_accepted = triangulated.is_valid & is_complete & is_wide
            accepted = candidates[is_accepted[local]]
            state.add_points(
                track_ids[is_accepted], triangulated.points[is_accepted], accepted
            )
            used += len(accepted)
            if round_index == self.parameters.trimming_rounds:
                break
            is_trimmed = ~is_accepted & ~is_complete
            keeps_inliers = is_trimmed & np.greater_equal(inlier_counts, 2)
            drops_worst = is_trimmed & ~keeps_inliers & np.greater_equal(sizes, 3)
            is_kept = (keeps_inliers[local] & is_inlier) | (
                drops_worst[local] & ~self._worst_of_groups(local, errors)
            )
            candidates = self._in_groups_of_two(
                candidates[is_kept], table.track_indices
            )
        return used

    @staticmethod
    def _in_groups_of_two(
        observations: IndexArray, track_indices: IntegerArray
    ) -> IndexArray:
        # Keep the observations of tracks with at least two of them.
        tracks = track_indices[observations]
        _, inverse, counts = np.unique(tracks, return_inverse=True, return_counts=True)
        return observations[counts[inverse] >= 2]

    @staticmethod
    def _worst_of_groups(groups: IntegerArray, errors: np.ndarray) -> BoolArray:
        # Mark the observation with the largest error of each group.
        order = np.lexsort((-errors, groups))
        sorted_groups = groups[order]
        is_first = np.ones(len(order), dtype=np.bool_)
        is_first[1:] = sorted_groups[1:] != sorted_groups[:-1]
        is_worst = np.zeros(len(order), dtype=np.bool_)
        is_worst[order[is_first]] = True
        return is_worst
