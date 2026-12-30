from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from multi_view_geometry import RayTriangulator, ViewRays
from view_graph import ImagePair, ViewGraph

from ..correspondence import CorrespondenceGraph
from ..reconstruction.model import ModelState, ReprojectionErrors
from ..two_view import TwoViewGeometry


@dataclass(frozen=True)
class ConsistentMatchFilter:
    """
    Keep the matches of every verified pair that agree with refined models.

    GLOMAP re-triangulates its final model from every pair of the database
    with at least ``min_num_matches`` matches (``RetriangulateTracks``, step 7
    of ``GlobalMapper::Solve``), with COLMAP's reprojection checks: pairs that
    rotation averaging or the inlier minimum dropped come back, such as the
    pairs where averaging cut a loop whose relative rotations a wrong focal
    length biased, while the matches of wrong pairs fail the checks. Tracks
    here are joined from matches before they are triangulated, so the checks
    select the matches: a match is kept when its two images belong to one
    model, a point reprojects within ``max_error_pixels`` into both images, in
    front of both cameras, and the model's points through either keypoint
    reproject within it into the other image, as COLMAP's merge of tracks
    requires. That point is the one triangulated from the two rays or one of
    the model's points through the keypoints: the rays of two cameras at nearly
    one center, as of a panoramic pair, meet nowhere or behind the cameras
    under the noise, although other images determine their points. A wrong match
    then fuses no tracks.

    Parameters
    ----------
    max_error_pixels : float, default 15.0
        Largest reprojection error of a kept match, GLOMAP's
        ``tri_complete_max_reproj_error`` and ``tri_merge_max_reproj_error``.
    minimum_match_count : int, default 15
        Fewest matches of a verified pair for its matches to be checked,
        GLOMAP's ``min_num_matches``.
    triangulator : RayTriangulator, optional
        Triangulation of the two rays of a match.

    Raises
    ------
    ValueError
        If the error is not positive and finite or the count negative.
    """

    max_error_pixels: float = 15.0
    minimum_match_count: int = 15
    triangulator: RayTriangulator = field(default_factory=RayTriangulator)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (math.isfinite(self.max_error_pixels) and self.max_error_pixels > 0.0):
            raise ValueError(
                f"Invalid max error pixels: must be positive and finite, got {self.max_error_pixels}."
            )
        if self.minimum_match_count < 0:
            raise ValueError(
                f"Invalid minimum match count: must not be negative, got {self.minimum_match_count}."
            )

    def view_graph(
        self, graph: CorrespondenceGraph, states: Sequence[ModelState]
    ) -> ViewGraph[TwoViewGeometry]:
        """
        Return the verified pairs with only the matches that agree with the models.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Every verified pair, with the keypoints of the models' graphs.
        states : Sequence[ModelState]
            Refined models, each registering images no other one registers.

        Returns
        -------
        ViewGraph[TwoViewGeometry]
            The pairs with a kept match, each with its kept matches.
        """
        image_models = np.full(graph.image_count, -1, dtype=np.int64)
        for index, state in enumerate(states):
            image_models[state.is_registered] = index
        offsets = graph.keypoints.offsets
        pairs = graph.view_graph.pairs
        candidates = [
            index
            for index, pair in enumerate(pairs)
            if pair.match_count >= max(self.minimum_match_count, 1)
            and image_models[pair.first_image] >= 0
            and image_models[pair.first_image] == image_models[pair.second_image]
        ]
        if not candidates:
            return ViewGraph(graph.image_count, [])
        sizes = np.array([pairs[index].match_count for index in candidates])
        first_images = np.repeat(
            [pairs[index].first_image for index in candidates], sizes
        ).astype(np.int64)
        second_images = np.repeat(
            [pairs[index].second_image for index in candidates], sizes
        ).astype(np.int64)
        matches = np.concatenate([pairs[index].matches for index in candidates])
        first_rows = offsets[first_images] + matches[:, 0]
        second_rows = offsets[second_images] + matches[:, 1]
        match_models = image_models[first_images]
        is_kept = np.zeros(len(matches), dtype=np.bool_)
        for index, state in enumerate(states):
            members = np.flatnonzero(np.equal(match_models, index))
            is_kept[members] = self._agrees(
                state,
                first_images[members],
                second_images[members],
                first_rows[members],
                second_rows[members],
            )
        starts = np.concatenate([[0], np.cumsum(sizes)])
        kept_pairs: list[ImagePair[TwoViewGeometry]] = []
        for position, index in enumerate(candidates):
            pair = pairs[index]
            is_pair_kept = is_kept[starts[position] : starts[position + 1]]
            if not np.any(is_pair_kept):
                continue
            scores = pair.match_scores
            kept_pairs.append(
                ImagePair(
                    pair.first_image,
                    pair.second_image,
                    pair.matches[is_pair_kept],
                    pair.geometry,
                    None if scores is None else scores[is_pair_kept],
                )
            )
        return ViewGraph(graph.image_count, kept_pairs)

    def _agrees(
        self,
        state: ModelState,
        first_images: IntegerArray,
        second_images: IntegerArray,
        first_rows: IntegerArray,
        second_rows: IntegerArray,
    ) -> BoolArray:
        """Return whether each match agrees with the model."""
        count = len(first_rows)
        keypoints = state.graph.keypoints
        images = np.concatenate([first_images, second_images])
        rows = np.concatenate([first_rows, second_rows])
        rays, is_valid = keypoints.rays(state.intrinsics, rows, images)
        rotations = state.rotations[images]
        centers = state.camera_centers[images]
        directions = cast(Float64Array, np.einsum("nji,nj->ni", rotations, rays))
        groups = np.tile(np.arange(count), 2)
        triangulated = self.triangulator.triangulate(
            ViewRays(centers, directions), groups, count
        )
        errors = ReprojectionErrors.of_keypoints(
            state, images, rows, triangulated.points[groups]
        )
        is_fit = np.less_equal(errors, self.max_error_pixels)
        is_intersecting = triangulated.is_valid & is_fit[:count] & is_fit[count:]
        # The model's point through each keypoint must fit the other one.
        table = state.graph.observations
        observations = table.row_observations[rows]
        tracks = np.where(
            observations >= 0, table.track_indices[np.maximum(observations, 0)], -1
        )
        has_point = (
            np.greater_equal(tracks, 0) & state.is_triangulated[np.maximum(tracks, 0)]
        )
        other = np.concatenate([np.arange(count, 2 * count), np.arange(count)])
        points = state.points[np.maximum(tracks, 0)]
        own_errors = ReprojectionErrors.of_keypoints(state, images, rows, points)
        other_errors = ReprojectionErrors.of_keypoints(
            state, images[other], rows[other], points
        )
        is_other_fit = np.less_equal(other_errors, self.max_error_pixels)
        is_point_fit = ~has_point | is_other_fit
        is_seen = (
            has_point & is_other_fit & np.less_equal(own_errors, self.max_error_pixels)
        )
        return (
            is_valid[:count]
            & is_valid[count:]
            & (is_intersecting | is_seen[:count] | is_seen[count:])
            & is_point_fit[:count]
            & is_point_fit[count:]
        )
