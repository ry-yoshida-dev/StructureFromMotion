from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
from view_graph import ImagePair, ViewGraph

from .geometry import TwoViewGeometry
from .rotation_loops import RotationLoops


@dataclass(frozen=True)
class PlanarAmbiguityResolver:
    """
    Choose between the two poses of each planar pair by the loops of the view graph.

    A plane seen in two views admits two relative poses that put it in front of
    both cameras and explain every inlier exactly, so no two-view criterion,
    cheirality and reprojection included, tells them apart. The relative
    rotations around a triangle of pairs compose to the identity only for the
    right poses, so each candidate is scored by the median error of the loops
    through its pair. The first pass lets every loop take the best candidates of
    its other pairs, which resolves pairs that are all planar together; later
    passes use the poses chosen so far, until no choice changes. A pair without
    loops keeps its first candidate, and the initialization checks it again.

    Parameters
    ----------
    max_pass_count : int, default 3
        Most passes over the ambiguous pairs.

    Raises
    ------
    ValueError
        If the pass count is not positive.
    """

    max_pass_count: int = 3

    def __post_init__(self) -> None:
        """Validate the pass count."""
        if self.max_pass_count < 1:
            raise ValueError(
                f"Invalid max pass count: must be positive, got {self.max_pass_count}."
            )

    def resolve(self, graph: ViewGraph[TwoViewGeometry]) -> ViewGraph[TwoViewGeometry]:
        """
        Return the graph with the best-closing pose selected for every ambiguous pair.

        Parameters
        ----------
        graph : ViewGraph[TwoViewGeometry]
            Verified pairs, some with two candidate poses.
        """
        ambiguous = [
            index
            for index, pair in enumerate(graph.pairs)
            if pair.geometry.is_ambiguous
        ]
        for current_pass in range(self.max_pass_count):
            pairs = list(graph.pairs)
            is_changed = False
            for index in ambiguous:
                geometry = pairs[index].geometry
                rotations = np.array(
                    [pose.rotation_matrix for pose in geometry.candidate_poses],
                    dtype=np.float64,
                )
                errors = RotationLoops.errors(
                    graph, index, rotations, is_any_candidate=current_pass == 0
                )
                if errors.shape[1] == 0:
                    continue
                best = int(np.argmin(np.median(errors, axis=1)))
                if best != geometry.selected_pose_index:
                    is_changed = True
                    pair = pairs[index]
                    pairs[index] = ImagePair(
                        pair.first_image,
                        pair.second_image,
                        pair.matches,
                        dataclasses.replace(geometry, selected_pose_index=best),
                        pair.match_scores,
                    )
            graph = ViewGraph(graph.image_count, pairs)
            if not is_changed and current_pass > 0:
                break
        return graph
