from __future__ import annotations

from typing import cast

import numpy as np
from array_type import Float64Array
from view_graph import ViewGraph

from .geometry import TwoViewGeometry


class RotationLoopErrorCalculator:
    """
    Calculate the rotation errors of the triangles of a view graph through one pair.

    For every image ``c`` paired with both images ``a`` and ``b`` of a pair, the
    relative rotations compose to the identity, ``R_ac^T R_bc R_ab = I``, when all
    three are right. A rotation that breaks the loops through its pair is the
    wrong one of the poses the matches allow, such as the twisted solution of a
    plane, which fits every inlier equally well.
    """

    @staticmethod
    def errors(
        graph: ViewGraph[TwoViewGeometry],
        pair_index: int,
        rotations: Float64Array,
        is_any_candidate: bool,
    ) -> Float64Array:
        """
        Return the loop errors of candidate rotations of a pair.

        Parameters
        ----------
        graph : ViewGraph[TwoViewGeometry]
            Verified pairs with their poses.
        pair_index : int
            The pair, whose candidate rotations map its first image's frame into
            its second's.
        rotations : Float64Array
            Candidate rotations of the pair, with shape (C, 3, 3).
        is_any_candidate : bool
            Whether a loop takes the candidates of its other two pairs that close it
            best, rather than their selected poses, so that ambiguous pairs can be
            resolved together.

        Returns
        -------
        Float64Array
            Angles in radians of ``R_ac^T R_bc R_ab`` with shape (C, T), one column
            per image ``c`` whose two pairs have poses.
        """
        pair = graph.pairs[pair_index]
        first, second = pair.first_image, pair.second_image
        thirds: list[int] = np.intersect1d(
            graph.neighbors(first), graph.neighbors(second)
        ).tolist()
        columns: list[Float64Array] = []
        for third in thirds:
            to_first = RotationLoopErrorCalculator._rotations(
                graph, first, third, is_any_candidate
            )
            to_second = RotationLoopErrorCalculator._rotations(
                graph, second, third, is_any_candidate
            )
            if len(to_first) == 0 or len(to_second) == 0:
                continue
            # Loops with shape (A, B, C, 3, 3) over the candidates of all three pairs.
            loops = (
                np.swapaxes(to_first, -1, -2)[:, np.newaxis, np.newaxis]
                @ to_second[np.newaxis, :, np.newaxis]
                @ rotations[np.newaxis, np.newaxis]
            )
            traces = cast(Float64Array, np.trace(loops, axis1=-2, axis2=-1))
            angles = np.arccos(np.clip(0.5 * (traces - 1.0), -1.0, 1.0))
            columns.append(np.min(angles, axis=(0, 1)))
        if not columns:
            return np.zeros((len(rotations), 0))
        return np.stack(columns, axis=1)

    @staticmethod
    def _rotations(
        graph: ViewGraph[TwoViewGeometry],
        source: int,
        target: int,
        is_any_candidate: bool,
    ) -> Float64Array:
        # Rotations (K, 3, 3) from the frame of ``source`` into that of ``target``.
        pair = graph.pair(source, target)
        geometry = pair.geometry
        poses = (
            geometry.candidate_poses
            if is_any_candidate
            else geometry.candidate_poses[
                geometry.selected_pose_index : geometry.selected_pose_index + 1
            ]
        )
        rotations = np.array(
            [pose.rotation_matrix for pose in poses], dtype=np.float64
        ).reshape(-1, 3, 3)
        return (
            rotations if pair.first_image == source else np.swapaxes(rotations, -1, -2)
        )
