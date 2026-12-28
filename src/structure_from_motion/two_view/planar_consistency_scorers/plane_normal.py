from __future__ import annotations

from dataclasses import dataclass
from typing import cast, override

import numpy as np
from array_type import Float64Array, IndexArray
from view_graph import ImagePair, ViewGraph

from ..geometry import TwoViewGeometry
from ..planar_consistency_scorer import PlanarConsistencyScorer


@dataclass(frozen=True)
class PlaneNormalPlanarConsistencyScorer(PlanarConsistencyScorer):
    """
    Score the candidates of a pair by the normal of its plane in the other pairs.

    The two poses of a plane seen in two views disagree on the normal of the
    plane. Another planar pair sharing an image and the plane, such as the next
    pair along a chain, sees that plane too: for the right candidates of both
    pairs the normal transported into the shared image, ``R n`` for the second
    image of a pair and ``n`` for its first, is the same, while a wrong candidate
    of either describes a different plane. This three-view constraint needs no
    loop of the view graph. Two pairs see the same plane when enough keypoints of
    the shared image are inliers of both homographies; one column per such pair.
    The plane distance gives no further constraint along a chain, since each pair
    fixes its own scale; around a loop the rotations of
    :class:`RotationLoopPlanarConsistencyScorer` constrain the poses.

    Parameters
    ----------
    minimum_shared_count : int, default 15
        Fewest keypoints of the shared image that are inliers of both pairs for
        them to see the same plane, COLMAP's ``min_num_inliers`` of a pair.

    Raises
    ------
    ValueError
        If the shared count is not positive.
    """

    minimum_shared_count: int = 15

    def __post_init__(self) -> None:
        """Validate the shared count."""
        if self.minimum_shared_count < 1:
            raise ValueError(
                f"Invalid minimum shared count: must be positive, got {self.minimum_shared_count}."
            )

    @override
    def errors(
        self,
        graph: ViewGraph[TwoViewGeometry],
        pair_index: int,
        is_any_candidate: bool,
    ) -> Float64Array:
        """Return the angles between the plane normals in the shared images, (C, T)."""
        pair = graph.pairs[pair_index]
        candidate_count = len(pair.geometry.candidate_poses)
        if not pair.geometry.is_planar:
            return np.zeros((candidate_count, 0))
        columns: list[Float64Array] = []
        for image in pair.images:
            normals = self._normals(pair, image, is_every_candidate=True)
            keypoints = self._keypoints(pair, image)
            for neighbor in cast(list[int], graph.neighbors(image).tolist()):
                other = graph.pair(image, neighbor)
                if other is pair or not other.geometry.is_planar:
                    continue
                shared = np.intersect1d(
                    keypoints, self._keypoints(other, image), assume_unique=True
                )
                if len(shared) < self.minimum_shared_count:
                    continue
                other_normals = self._normals(
                    other, image, is_every_candidate=is_any_candidate
                )
                cosines = np.clip(normals @ other_normals.T, -1.0, 1.0)
                columns.append(np.min(np.arccos(cosines), axis=1))
        if not columns:
            return np.zeros((candidate_count, 0))
        return np.stack(columns, axis=1)

    @staticmethod
    def _keypoints(pair: ImagePair[TwoViewGeometry], image: int) -> IndexArray:
        # The inlier keypoints of the pair in ``image``, ascending and unique.
        column = 0 if pair.first_image == image else 1
        return cast(IndexArray, np.unique(pair.matches[:, column]))

    @staticmethod
    def _normals(
        pair: ImagePair[TwoViewGeometry], image: int, is_every_candidate: bool
    ) -> Float64Array:
        # Unit normals (K, 3) of the plane of the pair's candidates, or of its
        # selected one, in the frame of ``image``.
        geometry = pair.geometry
        indices = (
            list(range(len(geometry.candidate_poses)))
            if is_every_candidate
            else [geometry.selected_pose_index]
        )
        normals = geometry.candidate_normals[indices]
        if image == pair.first_image:
            return normals
        rotations = np.array(
            [geometry.candidate_poses[index].rotation_matrix for index in indices],
            dtype=np.float64,
        )
        return cast(Float64Array, np.einsum("kij,kj->ki", rotations, normals))
