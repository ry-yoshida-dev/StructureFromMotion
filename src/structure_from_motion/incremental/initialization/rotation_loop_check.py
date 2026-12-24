from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import Float64Array

from ...correspondence import CorrespondenceGraph


@dataclass(frozen=True)
class RotationLoopCheck:
    """
    Check the relative rotation of a pair against the triangles it closes.

    For every image ``c`` paired with both images ``a`` and ``b``, the rotations
    of the three pairs compose to the identity, ``R_ac^T R_bc R_ab = I``, when
    all three are right. A pair whose rotation breaks most of its loops has the
    wrong one of the poses its matches allow, such as the twisted solution of a
    planar scene, which fits every inlier equally well and so passes two-view
    verification.

    Parameters
    ----------
    max_error : float
        Largest median loop error in radians of an accepted pair.
    """

    max_error: float

    def median_error(self, graph: CorrespondenceGraph, pair_index: int) -> float:
        """
        Return the median rotation error in radians of the loops through a pair.

        Returns
        -------
        float
            The median angle of ``R_ac^T R_bc R_ab`` over the images ``c`` paired
            with both images, or zero when no loop exists.
        """
        view_graph = graph.view_graph
        pair = view_graph.pairs[pair_index]
        first, second = pair.images
        thirds = np.intersect1d(
            view_graph.neighbors(first), view_graph.neighbors(second)
        )
        if pair.geometry.pose is None or len(thirds) == 0:
            return 0.0
        first_rotation = pair.geometry.pose.rotation_matrix
        to_first: list[Float64Array] = []
        to_second: list[Float64Array] = []
        for third in thirds.tolist():
            first_third = self._rotation(graph, first, third)
            second_third = self._rotation(graph, second, third)
            if first_third is None or second_third is None:
                continue
            to_first.append(first_third)
            to_second.append(second_third)
        if not to_first:
            return 0.0
        loops = (
            np.swapaxes(np.stack(to_first), -1, -2)
            @ np.stack(to_second)
            @ first_rotation
        )
        traces = cast(Float64Array, np.trace(loops, axis1=-2, axis2=-1))
        cosines = np.clip(0.5 * (traces - 1.0), -1.0, 1.0)
        return float(cast(np.float64, np.median(np.arccos(cosines))))

    def is_consistent(self, graph: CorrespondenceGraph, pair_index: int) -> bool:
        """Return whether the median loop error of a pair is within the maximum."""
        return self.median_error(graph, pair_index) <= self.max_error

    @staticmethod
    def _rotation(
        graph: CorrespondenceGraph, source: int, target: int
    ) -> Float64Array | None:
        # The rotation from the frame of ``source`` into that of ``target``.
        pair = graph.view_graph.pair(source, target)
        pose = pair.geometry.pose
        if pose is None:
            return None
        rotation = pose.rotation_matrix
        return rotation if pair.first_image == source else rotation.T
