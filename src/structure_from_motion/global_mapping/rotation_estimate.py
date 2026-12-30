from __future__ import annotations

from dataclasses import dataclass

from array_type import BoolArray, Float64Array, IntegerArray


@dataclass(frozen=True, eq=False)
class RotationEstimate:
    """
    Averaged rotations and the motions that agree with them.

    Attributes
    ----------
    rotations : Float64Array
        World-to-camera rotation of each image, (N, 3, 3); NaN where no
        motion of the last round of averaging reaches the image. An image all
        of whose motions that round then dropped keeps its rotation, but is in
        no component.
    is_motion_kept : BoolArray
        Whether each motion agrees with the rotations, (E,).
    image_components : IntegerArray
        Connected component of each image under the kept motions, numbered by
        decreasing size, -1 for images without a kept motion, (N,).
    """

    rotations: Float64Array
    is_motion_kept: BoolArray
    image_components: IntegerArray

    @property
    def component_count(self) -> int:
        """Return the number of connected components."""
        return int(self.image_components.max(initial=-1)) + 1
