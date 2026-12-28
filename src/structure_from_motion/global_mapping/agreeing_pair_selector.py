from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array
from rotation import SpecialOrthogonalAlgebra

from ..correspondence import CorrespondenceGraph
from .relative_motions import RelativeMotions
from .rotation_estimate import RotationEstimate


@dataclass(frozen=True)
class AgreeingPairSelector:
    """
    Select the verified pairs whose matches global mapping trusts after rotation averaging.

    A pair is trusted when its relative rotation agrees with the averaged
    rotations of its images, which belong to one connected component: the
    motions rotation averaging kept, and planar pairs one of whose two
    candidate rotations agrees, which rotation averaging thereby resolves.
    Every planar pair whose motion was not kept is tried: those that the other
    pairs left ambiguous, and those that they resolved to the wrong candidate,
    which rotation averaging then dropped. A planar pair whose candidates both
    agree within the threshold, as when the two decompositions differ little,
    is trusted too, since its matches are verified by the homography either way.

    Parameters
    ----------
    max_rotation_error : float
        Largest angle in radians between a pair's relative rotation and the one
        the averaged rotations imply.
    minimum_inlier_count : int
        Fewest inlier matches of a trusted planar pair, as of the motions.
    minimum_inlier_ratio : float, default 0.0
        Smallest fraction of its putative matches that a trusted planar pair's
        inliers make up, as of the motions.
    """

    max_rotation_error: float
    minimum_inlier_count: int
    minimum_inlier_ratio: float = 0.0

    def mask(
        self,
        graph: CorrespondenceGraph,
        motions: RelativeMotions,
        estimate: RotationEstimate,
    ) -> BoolArray:
        """
        Return whether each pair of the view graph is trusted, (P,).

        Parameters
        ----------
        graph : CorrespondenceGraph
            The verified pairs.
        motions : RelativeMotions
            The motions that entered rotation averaging.
        estimate : RotationEstimate
            The averaged rotations and the motions they kept.
        """
        view_graph = graph.view_graph
        is_trusted = np.zeros(view_graph.pair_count, dtype=np.bool_)
        is_trusted[motions.pair_indices[estimate.is_motion_kept]] = True
        components = estimate.image_components
        for index, pair in enumerate(view_graph.pairs):
            geometry = pair.geometry
            first, second = pair.first_image, pair.second_image
            if (
                is_trusted[index]
                or not geometry.is_ambiguous
                or geometry.inlier_count < self.minimum_inlier_count
                or geometry.inlier_ratio < self.minimum_inlier_ratio
                or components[first] < 0
                or components[first] != components[second]
            ):
                continue
            first_rotation, second_rotation = cast(
                list[Float64Array], list(estimate.rotations[[first, second]])
            )
            implied = second_rotation @ np.swapaxes(first_rotation, 0, 1)
            errors = [
                self.angle(candidate.rotation_matrix, implied)
                for candidate in geometry.candidate_poses
            ]
            is_trusted[index] = min(errors, default=np.inf) <= self.max_rotation_error
        return is_trusted

    @staticmethod
    def angle(first: Float64Array, second: Float64Array) -> float:
        """Return the angle in radians of the rotation between two rotation matrices."""
        return float(SpecialOrthogonalAlgebra.angles(first @ second.T))
