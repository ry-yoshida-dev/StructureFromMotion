from __future__ import annotations

import math

import numpy as np
from array_type import Float64Array


class AxisRotation:
    """Rotation matrices about a coordinate axis."""

    @staticmethod
    def matrix(axis: int, degrees: float) -> Float64Array:
        """
        Return the rotation by ``degrees`` about coordinate ``axis``.

        Parameters
        ----------
        axis : int
            0, 1, or 2 for the x, y, or z axis.
        degrees : float
            Counterclockwise angle about the axis.

        Returns
        -------
        Float64Array
            Rotation matrix with shape (3, 3).
        """
        cosine = math.cos(math.radians(degrees))
        sine = math.sin(math.radians(degrees))
        first, second = (axis + 1) % 3, (axis + 2) % 3
        matrix = np.eye(3)
        matrix[first, first] = cosine
        matrix[first, second] = -sine
        matrix[second, first] = sine
        matrix[second, second] = cosine
        return matrix
