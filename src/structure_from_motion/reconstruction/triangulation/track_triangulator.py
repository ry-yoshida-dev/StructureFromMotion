from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray, IntegerArray
from multi_view_geometry import RayTriangulator, ViewRays

from ..model import ModelState, ReprojectionErrors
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
        Triangulate again the tracks of image pairs that are under-reconstructed.

        As COLMAP does, a pair of registered images is under-reconstructed when
        fewer than the minimum ratio of its matches join one point in both
        images; each such pair is tried a limited number of times per model, and
        the untriangulated tracks of its matches are created with the relaxed
        threshold and the triangulated ones continued.

        Returns
        -------
        int
            Number of observations that became used.
        """
        parameters = self.parameters
        table = state.graph.observations
        view_graph = state.graph.view_graph
        offsets = state.graph.keypoints.offsets
        image_pairs = view_graph.image_pairs
        is_candidate = (
            state.is_registered[image_pairs[:, 0]]
            & state.is_registered[image_pairs[:, 1]]
            & (
                state.retriangulation_trials
                < parameters.retriangulation_max_trial_count
            )
        )
        tracks: list[IntegerArray] = []
        tried: list[int] = []
        for index in np.flatnonzero(is_candidate).tolist():
            pair = view_graph.pairs[index]
            first = table.row_observations[
                offsets[pair.first_image] + pair.matches[:, 0]
            ]
            second = table.row_observations[
                offsets[pair.second_image] + pair.matches[:, 1]
            ]
            is_tracked = np.greater_equal(first, 0) & np.greater_equal(second, 0)
            first, second = first[is_tracked], second[is_tracked]
            is_joined = (
                state.is_used[first]
                & state.is_used[second]
                & np.equal(table.track_indices[first], table.track_indices[second])
            )
            if np.count_nonzero(
                is_joined
            ) >= parameters.retriangulation_minimum_ratio * max(pair.match_count, 1):
                continue
            tried.append(index)
            tracks.append(table.track_indices[first])
            tracks.append(table.track_indices[second])
        if not tried:
            return 0
        state.record_retriangulation(np.array(tried, dtype=np.int64))
        candidates = np.unique(np.concatenate(tracks))
        created = self.create_points(
            state, candidates, parameters.retriangulation_max_error_pixels
        )
        return created + self.continue_tracks(state, table.of_tracks(candidates))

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
        errors = ReprojectionErrors.compute_used(state, candidates)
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
        tracks = np.unique(tracks)
        candidates = table.of_tracks(tracks[~state.is_triangulated[tracks]])
        candidates = candidates[
            state.is_registered[table.image_indices[candidates]]
            & state.is_ray_valid[candidates]
        ]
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
            errors = ReprojectionErrors.compute(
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
            is_inlier_kept = is_trimmed & np.greater_equal(inlier_counts, 2)
            is_worst_dropped = is_trimmed & ~is_inlier_kept & np.greater_equal(sizes, 3)
            is_kept = (is_inlier_kept[local] & is_inlier) | (
                is_worst_dropped[local] & ~self._worst_of_groups(local, errors)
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
    def _worst_of_groups(groups: IntegerArray, errors: Float64Array) -> BoolArray:
        # Mark the observation with the largest error of each group.
        order = np.lexsort((-errors, groups))
        sorted_groups = groups[order]
        is_first = np.ones(len(order), dtype=np.bool_)
        is_first[1:] = sorted_groups[1:] != sorted_groups[:-1]
        is_worst = np.zeros(len(order), dtype=np.bool_)
        is_worst[order[is_first]] = True
        return is_worst
