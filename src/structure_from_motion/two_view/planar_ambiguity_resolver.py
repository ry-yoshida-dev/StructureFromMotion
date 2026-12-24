from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import Float64Array
from view_graph import ImagePair, ViewGraph

from .geometry import TwoViewGeometry
from .planar_consistencies import (
    PlaneNormalPlanarConsistency,
    RotationLoopPlanarConsistency,
)
from .planar_consistency import PlanarConsistency
from .planar_resolution_method import PlanarResolutionMethod


@dataclass(frozen=True)
class PlanarAmbiguityResolver:
    """
    Choose between the two poses of each planar pair by the other pairs of the graph.

    A plane seen in two views admits two relative poses that put it in front of
    both cameras and explain every inlier exactly, so no two-view criterion,
    cheirality and reprojection included, tells them apart. Other pairs do: the
    rotations around a triangle of pairs compose to the identity, and pairs
    sharing an image and the plane agree on its normal, only for the right poses.
    Each candidate is scored by the median of the errors of the configured
    evidence. The first pass lets every other pair offer its best candidate,
    which resolves pairs that are all planar together; later passes use the poses
    chosen so far, until no choice changes. A pair is marked resolved only when
    its best candidate agrees clearly better than the other; a pair without
    evidence, or whose candidates agree alike, stays unresolved and never starts
    a model. The median error of each selected pose against the selected poses of
    the other pairs is kept as its ``pose_consistency_error``.

    Parameters
    ----------
    method : PlanarResolutionMethod, default PlanarResolutionMethod.LOOPS_AND_NORMALS
        Which evidence scores the candidates.
    max_pass_count : int, default 3
        Most passes over the ambiguous pairs.
    max_error_ratio : float, default 0.5
        Largest median error of the best candidate over that of the other
        candidates for the pair to count as resolved.
    minimum_shared_count : int, default 15
        Fewest keypoints that two planar pairs must share as inliers in their
        common image to see the same plane (see
        :class:`PlaneNormalPlanarConsistency`).

    Raises
    ------
    ValueError
        If the pass count or shared count is not positive or the ratio not in
        (0, 1].
    """

    method: PlanarResolutionMethod = PlanarResolutionMethod.LOOPS_AND_NORMALS
    max_pass_count: int = 3
    max_error_ratio: float = 0.5
    minimum_shared_count: int = 15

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
        if self.minimum_shared_count < 1:
            raise ValueError(
                f"Invalid minimum shared count: must be positive, got {self.minimum_shared_count}."
            )

    def build_consistencies(self) -> tuple[PlanarConsistency, ...]:
        """Return the evidence of the configured method."""
        normals = PlaneNormalPlanarConsistency(self.minimum_shared_count)
        match self.method:
            case PlanarResolutionMethod.LOOPS_AND_NORMALS:
                return (RotationLoopPlanarConsistency(), normals)
            case PlanarResolutionMethod.PLANE_NORMALS:
                return (normals,)
            case PlanarResolutionMethod.ROTATION_LOOPS:
                return (RotationLoopPlanarConsistency(),)

    def resolve(self, graph: ViewGraph[TwoViewGeometry]) -> ViewGraph[TwoViewGeometry]:
        """
        Return the graph with the best-agreeing pose selected for every ambiguous pair.

        Parameters
        ----------
        graph : ViewGraph[TwoViewGeometry]
            Verified pairs, some with two candidate poses.
        """
        consistencies = self.build_consistencies()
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
                errors = self._errors(
                    consistencies, graph, index, is_any_candidate=current_pass == 0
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
                    pairs[index] = self._with_geometry(
                        pairs[index],
                        dataclasses.replace(
                            geometry,
                            selected_pose_index=best,
                            is_pose_resolved=is_resolved,
                        ),
                    )
            graph = ViewGraph(graph.image_count, pairs)
            if not is_changed and current_pass > 0:
                break
        pairs = list(graph.pairs)
        for index in ambiguous:
            geometry = pairs[index].geometry
            errors = self._errors(consistencies, graph, index, is_any_candidate=False)
            error = (
                float(
                    np.median(cast(Float64Array, errors[geometry.selected_pose_index]))
                )
                if errors.shape[1] > 0
                else math.inf
            )
            pairs[index] = self._with_geometry(
                pairs[index],
                dataclasses.replace(geometry, pose_consistency_error=error),
            )
        return ViewGraph(graph.image_count, pairs)

    @staticmethod
    def _errors(
        consistencies: tuple[PlanarConsistency, ...],
        graph: ViewGraph[TwoViewGeometry],
        pair_index: int,
        is_any_candidate: bool,
    ) -> Float64Array:
        # The pooled errors (C, T) of every piece of evidence.
        return np.concatenate(
            [
                consistency.errors(graph, pair_index, is_any_candidate)
                for consistency in consistencies
            ],
            axis=1,
        )

    @staticmethod
    def _with_geometry(
        pair: ImagePair[TwoViewGeometry], geometry: TwoViewGeometry
    ) -> ImagePair[TwoViewGeometry]:
        # The pair with another geometry.
        return ImagePair(
            pair.first_image,
            pair.second_image,
            pair.matches,
            geometry,
            pair.match_scores,
        )
