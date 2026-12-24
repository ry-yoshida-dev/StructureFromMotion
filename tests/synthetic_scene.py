from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array, IntegerArray

from structure_from_motion import MatchedImages


@dataclass(frozen=True, eq=False)
class SyntheticScene:
    """
    Matched images of a synthetic scene and its ground truth.

    Attributes
    ----------
    images : MatchedImages
        Keypoints and putative matches, with noise and wrong matches.
    rotations : Float64Array
        True world-to-camera rotations, (N, 3, 3).
    translations : Float64Array
        True world-to-camera translations, (N, 3).
    points : Float64Array
        True world points, (M, 3).
    image_components : IntegerArray
        Connected component of each image, (N,).
    keypoint_points : list[IntegerArray]
        True point of each keypoint of each image, -1 for distractors.
    """

    images: MatchedImages
    rotations: Float64Array
    translations: Float64Array
    points: Float64Array
    image_components: IntegerArray
    keypoint_points: list[IntegerArray]

    @property
    def camera_centers(self) -> Float64Array:
        """Return the true camera centers, (N, 3)."""
        return -(self.rotations.transpose(0, 2, 1) @ self.translations[..., None])[
            ..., 0
        ]
