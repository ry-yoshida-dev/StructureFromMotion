from __future__ import annotations

import numpy as np
from array_type import IntegerArray


class ComponentRanking:
    """Components renumbered by decreasing size, as GLOMAP keeps the largest first."""

    @staticmethod
    def ranked(labels: IntegerArray) -> IntegerArray:
        """
        Return the labels renumbered so that component 0 is the largest, (N,).

        Ties keep the order of their labels; -1, for no component, stays.

        Parameters
        ----------
        labels : IntegerArray
            Component of each element, -1 for none, (N,).
        """
        is_member = labels >= 0
        sizes = np.bincount(labels[is_member], minlength=1)
        order = np.argsort(-sizes, kind="stable")
        rank = np.empty(len(sizes), dtype=np.int64)
        rank[order] = np.arange(len(sizes))
        ranked = np.full(len(labels), -1, dtype=np.int64)
        ranked[is_member] = rank[labels[is_member]]
        return ranked
