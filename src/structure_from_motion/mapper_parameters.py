from __future__ import annotations

from abc import ABC, abstractmethod

from .mapper import Mapper


class MapperParameters(ABC):
    """Settings of a mapper, which build it."""

    @abstractmethod
    def build_mapper(self) -> Mapper:
        """Return the mapper these settings describe."""
