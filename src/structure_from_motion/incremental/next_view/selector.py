from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from array_type import Float64Array, IntegerArray

from ...reconstruction.model import ModelState


class NextViewSelector(ABC):
    """Rank the unregistered images of a model by how well they would register."""

    def rank(
        self, state: ModelState, minimum_visible_count: int, max_failure_count: int
    ) -> IntegerArray:
        """
        Return the candidate images, the best first.

        Candidates are available images, neither registered nor filtered, that
        failed to register fewer than ``max_failure_count`` times and see at
        least ``minimum_visible_count`` points of the model.

        Parameters
        ----------
        state : ModelState
            The growing model.
        minimum_visible_count : int
            Fewest visible points of a candidate.
        max_failure_count : int
            Failed registrations after which an image is no longer tried.
        """
        candidates = np.flatnonzero(
            state.is_available
            & ~state.is_registered
            & ~state.is_filtered
            & (state.registration_failures < max_failure_count)
            & (state.visible_counts >= minimum_visible_count)
        )
        if len(candidates) == 0:
            return candidates
        scores = self.scores(state, candidates)
        return candidates[np.argsort(-scores, kind="stable")]

    @abstractmethod
    def scores(self, state: ModelState, images: IntegerArray) -> Float64Array:
        """
        Score candidate images, higher for better candidates.

        Parameters
        ----------
        state : ModelState
            The growing model.
        images : IntegerArray
            Candidate images, ascending, with shape (C,).

        Returns
        -------
        Float64Array
            Scores with shape (C,).
        """
