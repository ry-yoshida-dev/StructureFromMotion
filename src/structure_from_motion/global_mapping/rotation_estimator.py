from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field

import numpy as np
from multi_view_geometry import (
    GlobalRotationAverager,
    GraphEdges,
    RelativeRotations,
    RotationAveragingParameters,
)

from .component_ranking import ComponentRanking
from .relative_motions import RelativeMotions
from .rotation_estimate import RotationEstimate


@dataclass(frozen=True)
class GlobalRotationEstimator:
    """
    Average the relative rotations and drop the motions that disagree, as GLOMAP does.

    Each round averages the rotations of the kept motions and then drops the
    motions whose relative rotation is more than ``max_rotation_error`` from
    the averaged ones; GLOMAP runs two rounds, the first to filter and the
    second for the final rotations (``GlobalMapper::Solve``, step 3). Where
    GLOMAP keeps only the largest connected component, every component is kept
    and numbered by size.

    Parameters
    ----------
    averaging : RotationAveragingParameters, optional
        Settings of the rotation averaging.
    max_rotation_error : float, default radians(10)
        Largest angle of a kept motion against the averaged rotations, GLOMAP's
        ``InlierThresholdOptions::max_rotation_error``.
    round_count : int, default 2
        Rounds of averaging and filtering.
    is_weighted : bool, default False
        Whether each motion is weighted by its inlier count; GLOMAP's
        ``RotationEstimatorOptions::use_weight`` is off by default. It sets the
        ``is_weighted`` of ``averaging``, which supplies the weights.

    Raises
    ------
    ValueError
        If the angle is not positive and finite, the round count not positive,
        or ``averaging`` is weighted while ``is_weighted`` is not, since only
        ``is_weighted`` supplies the weights.
    """

    averaging: RotationAveragingParameters = field(
        default_factory=RotationAveragingParameters
    )
    max_rotation_error: float = math.radians(10.0)
    round_count: int = 2
    is_weighted: bool = False

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not (np.isfinite(self.max_rotation_error) and self.max_rotation_error > 0.0):
            raise ValueError(
                f"Invalid max rotation error: must be positive and finite, got {self.max_rotation_error}."
            )
        if self.round_count < 1:
            raise ValueError(
                f"Invalid round count: must be positive, got {self.round_count}."
            )
        if self.averaging.is_weighted and not self.is_weighted:
            raise ValueError(
                "Invalid averaging: weighted averaging takes the inlier counts that "
                + "is_weighted supplies, so set is_weighted instead."
            )

    def estimate(self, motions: RelativeMotions, image_count: int) -> RotationEstimate:
        """
        Return the averaged rotations of ``image_count`` images.

        Parameters
        ----------
        motions : RelativeMotions
            The relative rotations of the pairs.
        image_count : int
            Number of images N.
        """
        averager = GlobalRotationAverager(
            dataclasses.replace(self.averaging, is_weighted=self.is_weighted)
        )
        is_kept = np.ones(motions.count, dtype=np.bool_)
        rotations = np.full((image_count, 3, 3), np.nan)
        for _ in range(self.round_count):
            kept = np.flatnonzero(is_kept)
            result = averager.average(
                RelativeRotations(
                    motions.pairs[kept],
                    motions.rotations[kept],
                    image_count,
                    weights=(
                        motions.inlier_counts[kept].astype(np.float64)
                        if self.is_weighted
                        else None
                    ),
                )
            )
            rotations = result.rotations
            is_agreeing = np.less_equal(result.residual_angles, self.max_rotation_error)
            is_kept[kept[~is_agreeing]] = False
        return RotationEstimate(
            rotations=rotations,
            is_motion_kept=is_kept,
            image_components=ComponentRanking.ranked(
                GraphEdges(motions.pairs[is_kept], image_count).component_indices
            ),
        )
