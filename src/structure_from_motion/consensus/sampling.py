from __future__ import annotations

from enum import Enum


class ConsensusSampling(Enum):
    """
    Which correspondences form the minimal samples of sample consensus.

    Attributes
    ----------
    PROSAC : ConsensusSampling
        PROSAC (Chum and Matas, 2005): samples drawn from the most reliable
        correspondences first, such as matches with the best scores or points of
        the longest tracks, widening to all of them. The default: it finds a good
        model after far fewer samples when the ranking is informative, and falls
        back to uniform sampling when it is not.
    UNIFORM : ConsensusSampling
        Samples drawn uniformly at random, ignoring any ranking.
    """

    PROSAC = "prosac"
    UNIFORM = "uniform"

    @property
    def is_ranked(self) -> bool:
        """
        Whether the sampler uses a ranking of the correspondences.

        Returns
        -------
        bool
            ``True`` only for PROSAC.
        """
        return self is ConsensusSampling.PROSAC
