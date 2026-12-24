from __future__ import annotations

from abc import ABC, abstractmethod

from .mapper import Mapper


class MapperParameters(ABC):
    """Settings of a mapper, which build it."""

    @abstractmethod
    def build_mapper(self, seed: int) -> Mapper:
        """
        Return the mapper these settings describe.

        Parameters
        ----------
        seed : int
            Seed of the random choices of the mapper, the pipeline's seed.
        """
