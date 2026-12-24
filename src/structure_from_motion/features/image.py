from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True, eq=False)
class ImageFeatures:
    """
    Keypoints of one image and the intrinsic of the camera that took it.

    Parameters
    ----------
    intrinsic_index : int
        Index of the image's intrinsic in :class:`MatchedImages`; images taken by
        one physical camera share it.
    keypoints : array_like
        Keypoint pixels with shape (K, 2), in the pixel origin of the intrinsic.
    keypoint_covariances : array_like, optional
        Pixel covariance of each keypoint with shape (K, 2, 2), such as from the
        detection scale. Defaults to the isotropic standard deviation of the
        pipeline.

    Raises
    ------
    ValueError
        If the intrinsic index is negative, the keypoints are not finite with
        shape (K, 2), or the covariances are not finite, symmetric, and positive
        definite with shape (K, 2, 2).
    """

    intrinsic_index: int
    keypoints: Float64Array
    keypoint_covariances: Float64Array | None = None

    def __post_init__(self) -> None:
        """Validate the keypoints and store read-only copies."""
        if self.intrinsic_index < 0:
            raise ValueError(
                f"Invalid intrinsic index: must not be negative, got {self.intrinsic_index}."
            )
        keypoints = np.array(self.keypoints, dtype=np.float64, copy=True)
        if keypoints.ndim != 2 or keypoints.shape[-1] != 2:
            raise ValueError(
                f"Invalid keypoints: must have shape (K, 2), got shape {keypoints.shape}."
            )
        if not np.all(np.isfinite(keypoints)):
            raise ValueError("Invalid keypoints: must be finite.")
        keypoints.setflags(write=False)
        object.__setattr__(self, "keypoints", keypoints)
        if self.keypoint_covariances is not None:
            covariances = np.array(
                self.keypoint_covariances, dtype=np.float64, copy=True
            )
            expected = (len(keypoints), 2, 2)
            if covariances.shape != expected:
                raise ValueError(
                    f"Invalid keypoint covariances: must have shape {expected}, got shape {covariances.shape}."
                )
            if not np.all(np.isfinite(covariances)):
                raise ValueError("Invalid keypoint covariances: must be finite.")
            if not np.allclose(covariances, np.swapaxes(covariances, -1, -2)):
                raise ValueError("Invalid keypoint covariances: must be symmetric.")
            if len(covariances) > 0 and np.any(np.linalg.eigvalsh(covariances) <= 0.0):
                raise ValueError(
                    "Invalid keypoint covariances: must be positive definite."
                )
            covariances.setflags(write=False)
            object.__setattr__(self, "keypoint_covariances", covariances)

    @property
    def keypoint_count(self) -> int:
        """Return the number of keypoints K."""
        return len(self.keypoints)
