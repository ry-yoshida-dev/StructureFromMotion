from __future__ import annotations

from typing import cast

import numpy as np
from array_type import Float64Array
from rotation import SpecialOrthogonalAlgebra

from structure_from_motion import CorrespondenceGraph, ReconstructedModel


class PoseConsistency:
    """
    Agreement of a model's rotations with the relative poses of its verified pairs.

    Unlike the reprojection error, which stays near the noise for a model bent
    by a wrong focal length, the angle between each pair's relative rotation
    and the one the model's rotations imply grows with the bend, without
    ground truth.
    """

    @staticmethod
    def angles(model: ReconstructedModel, graph: CorrespondenceGraph) -> Float64Array:
        """
        Return the angle in degrees of each pair of the model's images, (E,).

        For a planar pair the candidate closest to the model counts.

        Parameters
        ----------
        model : ReconstructedModel
            A model whose point tracks index ``graph``.
        graph : CorrespondenceGraph
            The graph of the model's mapping result.
        """
        indices = np.full(graph.image_count, -1, dtype=np.int64)
        indices[model.image_indices] = np.arange(model.image_count)
        positions: list[int] = indices.tolist()
        angles: list[float] = []
        for pair in graph.view_graph.pairs:
            first = positions[pair.first_image]
            second = positions[pair.second_image]
            if first < 0 or second < 0 or not pair.geometry.candidate_poses:
                continue
            implied = cast(
                Float64Array, model.rotations[second] @ model.rotations[first].T
            )
            angles.append(
                min(
                    float(
                        SpecialOrthogonalAlgebra.angles(
                            candidate.rotation_matrix @ implied.T
                        )
                    )
                    for candidate in pair.geometry.candidate_poses
                )
            )
        return np.degrees(np.array(angles, dtype=np.float64))
