from __future__ import annotations

import numpy as np
from array_type import IntegerArray


class InitializationTrials:
    """
    Record of the initial pairs tried during one pass over the images.

    A pair is tried at most once, and an image takes part in at most
    ``max_image_trial_count`` trials, COLMAP's ``init_max_reg_trials``, so that a
    poorly connected image cannot start model after model.

    Parameters
    ----------
    image_count : int
        Number of images N.
    max_image_trial_count : int
        Most trials an image takes part in.

    Raises
    ------
    ValueError
        If the image count is negative or the trial count not positive.
    """

    def __init__(self, image_count: int, max_image_trial_count: int) -> None:
        """Start with no trials."""
        if image_count < 0:
            raise ValueError(
                f"Invalid image count: must not be negative, got {image_count}."
            )
        if max_image_trial_count < 1:
            raise ValueError(
                f"Invalid max image trial count: must be positive, got {max_image_trial_count}."
            )
        self._tried: set[int] = set()
        self._image_trial_counts: IntegerArray = np.zeros(image_count, dtype=np.int64)
        self._max_image_trial_count: int = max_image_trial_count

    @property
    def image_trial_counts(self) -> IntegerArray:
        """Trials each image took part in, (N,)."""
        return self._image_trial_counts

    def is_allowed(self, pair_index: int, images: tuple[int, int]) -> bool:
        """Return whether the pair ``pair_index``, which joins ``images``, may be tried."""
        return pair_index not in self._tried and bool(
            np.all(
                np.less(
                    self._image_trial_counts[list(images)],
                    self._max_image_trial_count,
                )
            )
        )

    def record(self, pair_index: int, images: tuple[int, int]) -> None:
        """Count a trial of the pair ``pair_index``, which joins ``images``."""
        self._tried.add(pair_index)
        self._image_trial_counts[list(images)] += 1
