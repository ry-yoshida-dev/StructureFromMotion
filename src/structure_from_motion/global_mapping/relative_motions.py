from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray

from ..correspondence import CorrespondenceGraph


@dataclass(frozen=True, eq=False)
class RelativeMotions:
    """
    The relative poses of the verified pairs that global mapping averages.

    A pair contributes its relative rotation when its pose is known: calibrated
    pairs, planar pairs whose candidate the other pairs resolved, and panoramic
    pairs, whose pure rotation GLOMAP also averages. Planar pairs left ambiguous
    are left out, since either candidate may be wrong. A pair contributes its
    baseline direction, used only by translation averaging, when its
    configuration determines it, so panoramic pairs give rotations only. Every
    pair still joins tracks, whose rays the joint positioning uses.

    Attributes
    ----------
    pair_indices : IntegerArray
        Index of each motion's pair in the view graph, (E,).
    pairs : IntegerArray
        First and second image of each motion, (E, 2).
    rotations : Float64Array
        Relative rotations ``R_j R_i^T`` from the first image's frame into the
        second's, (E, 3, 3).
    translations : Float64Array
        Unit relative translations in the second image's frame, zero for a pure
        rotation, (E, 3).
    is_translation_determined : BoolArray
        Whether each motion determines its baseline direction, (E,).
    inlier_counts : IntegerArray
        Inlier matches of each motion, (E,).
    """

    pair_indices: IntegerArray
    pairs: IntegerArray
    rotations: Float64Array
    translations: Float64Array
    is_translation_determined: BoolArray
    inlier_counts: IntegerArray

    @classmethod
    def from_graph(
        cls,
        graph: CorrespondenceGraph,
        minimum_inlier_count: int,
        minimum_inlier_ratio: float = 0.0,
    ) -> RelativeMotions:
        """
        Collect the motions of the pairs of ``graph`` with enough inliers.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Verified pairs with their two-view geometries.
        minimum_inlier_count : int
            Fewest inlier matches of a used pair, GLOMAP's ``min_inlier_num``.
        minimum_inlier_ratio : float, default 0.0
            Smallest fraction of its putative matches that a used pair's inliers
            make up, GLOMAP's ``min_inlier_ratio``; pairs whose matches were not
            recorded pass.
        """
        indices: list[int] = []
        rotations: list[Float64Array] = []
        translations: list[Float64Array] = []
        is_determined: list[bool] = []
        counts: list[int] = []
        for index, pair in enumerate(graph.view_graph.pairs):
            geometry = pair.geometry
            pose = geometry.pose
            if (
                pose is None
                or not geometry.is_pose_resolved
                or geometry.inlier_count < minimum_inlier_count
                or geometry.inlier_ratio < minimum_inlier_ratio
            ):
                continue
            indices.append(index)
            rotations.append(pose.rotation_matrix)
            translation = np.asarray(pose.translation, dtype=np.float64)
            length = float(np.linalg.norm(translation))
            is_translation = (
                geometry.configuration.is_translation_determined and length > 0.0
            )
            translations.append(translation / length if is_translation else np.zeros(3))
            is_determined.append(is_translation)
            counts.append(geometry.inlier_count)
        pair_indices = np.array(indices, dtype=np.int64)
        return cls(
            pair_indices=pair_indices,
            pairs=graph.view_graph.image_pairs[pair_indices].reshape(-1, 2),
            rotations=np.array(rotations, dtype=np.float64).reshape(-1, 3, 3),
            translations=np.array(translations, dtype=np.float64).reshape(-1, 3),
            is_translation_determined=np.array(is_determined, dtype=np.bool_),
            inlier_counts=np.array(counts, dtype=np.int64),
        )

    @property
    def count(self) -> int:
        """Return the number of motions E."""
        return len(self.pair_indices)

    def world_directions(self, rotations: Float64Array) -> Float64Array:
        """
        Return the unit direction from the first to the second camera center.

        Parameters
        ----------
        rotations : Float64Array
            World-to-camera rotation of each image, (N, 3, 3).

        Returns
        -------
        Float64Array
            ``-R_j^T t_ij`` of each motion in the world frame, (E, 3); zero where
            the translation is not determined.
        """
        second = rotations[self.pairs[:, 1]]
        return cast(Float64Array, -np.einsum("eji,ej->ei", second, self.translations))
