from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import cast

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
    passes use the poses chosen so far, until no choice changes. A pair is marked
    resolved only when its best candidate closes the loops clearly better than
    the other; a pair without loops, or whose candidates close them alike, stays
    unresolved, and the initialization tries both of its poses.

    Parameters
    ----------
    max_pass_count : int, default 3
        Most passes over the ambiguous pairs.
    max_error_ratio : float, default 0.5
        Largest median loop error of the best candidate over that of the other
        candidates for the pair to count as resolved.

    Raises
    ------
    ValueError
        If the pass count is not positive or the ratio not in (0, 1].
    """

    max_pass_count: int = 3
    max_error_ratio: float = 0.5

    def __post_init__(self) -> None:
        """Validate the settings."""
        if self.max_pass_count < 1:
            raise ValueError(
                f"Invalid max pass count: must be positive, got {self.max_pass_count}."
            )
        if not 0.0 < self.max_error_ratio <= 1.0:
            raise ValueError(
                f"Invalid max error ratio: must lie in (0, 1], got {self.max_error_ratio}."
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
                medians = cast(list[float], np.median(errors, axis=1).tolist())
                best = int(np.argmin(medians))
                runner_up = min(medians[:best] + medians[best + 1 :])
                is_resolved = medians[best] < self.max_error_ratio * runner_up
                if (
                    best != geometry.selected_pose_index
                    or is_resolved != geometry.is_pose_resolved
                ):
                    is_changed = True
                    pair = pairs[index]
                    pairs[index] = ImagePair(
                        pair.first_image,
                        pair.second_image,
                        pair.matches,
                        dataclasses.replace(
                            geometry,
                            selected_pose_index=best,
                            is_pose_resolved=is_resolved,
                        ),
                        pair.match_scores,
                    )
            graph = ViewGraph(graph.image_count, pairs)
            if not is_changed and current_pass > 0:
                break
        return graph
