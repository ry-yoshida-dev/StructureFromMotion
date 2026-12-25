from __future__ import annotations

from enum import Enum

from .global_mapping import GlobalMapperParameters
from .incremental import IncrementalMapperParameters
from .mapper_parameters import MapperParameters


class MapperMethod(Enum):
    """
    How the models are reconstructed from the correspondence graph.

    A convenience for the default settings of each mapper: the mapper actually
    used is the one of the type of ``StructureFromMotionParameters.mapper``,
    which can also be built directly with other settings.

    Attributes
    ----------
    INCREMENTAL : MapperMethod
        COLMAP's incremental mapping: one image at a time from an initial pair,
        with local and global bundle adjustment. The most robust on weak or
        sequential view graphs, such as forward motion, and the default.
    GLOBAL : MapperMethod
        GLOMAP's global mapping: rotation averaging, joint positioning of
        cameras and points, and bundle adjustment once. Far faster on large,
        well-connected view graphs, and, since the tracks are joined only from
        the pairs that agree with the averaged rotations, unaffected by a few
        wrong pairs between look-alike views that turn an incremental model;
        less robust where the rotations or the positions are weakly determined.
    """

    INCREMENTAL = "incremental"
    GLOBAL = "global"

    def build(self) -> MapperParameters:
        """Return the default settings of the mapper."""
        match self:
            case MapperMethod.INCREMENTAL:
                return IncrementalMapperParameters()
            case MapperMethod.GLOBAL:
                return GlobalMapperParameters()
