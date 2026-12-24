from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array
from rotation import RotationMatrix


@dataclass(frozen=True)
class SimilarityAlignment:
    """
    Similarity transform ``x -> scale * R @ x + t`` fitted by Umeyama's method.

    Attributes
    ----------
    scale : float
        Scale factor.
    rotation : Float64Array
        Rotation R, (3, 3).
    translation : Float64Array
        Translation t, (3,).
    """

    scale: float
    rotation: Float64Array
    translation: Float64Array

    @classmethod
    def fit(cls, source: Float64Array, target: Float64Array) -> SimilarityAlignment:
        """Fit the transform mapping ``source`` onto ``target``, both (M, 3)."""
        source_center = source.mean(axis=0)
        target_center = target.mean(axis=0)
        centered_source = source - source_center
        centered_target = target - target_center
        rotation = np.asarray(
            RotationMatrix.align_vectors(
                centered_source, centered_target
            ).rotation_matrix,
            dtype=np.float64,
        )
        scale = float(
            np.sum(centered_target * (centered_source @ rotation.T))
            / np.sum(centered_source * centered_source)
        )
        translation = target_center - scale * rotation @ source_center
        return cls(scale=scale, rotation=rotation, translation=translation)

    def apply(self, points: Float64Array) -> Float64Array:
        """Transform points (M, 3)."""
        return self.scale * points @ self.rotation.T + self.translation
