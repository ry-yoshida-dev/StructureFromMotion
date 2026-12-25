from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from array_type import IndexArray, IntegerArray
from multi_view_geometry import GlobalPositions

from .component_ranking import ComponentRanking


@dataclass(frozen=True, eq=False)
class PositionedTracks:
    """
    Camera centers and points from global positioning, with the tracks they belong to.

    A track whose supported observations fall into several components of the
    rotations is positioned once per component, as separate points, so that no
    point ties images whose rotations are not related.

    Attributes
    ----------
    positions : GlobalPositions
        Centers of the N images and the positioned points, with the residual of
        each observation.
    observations : IntegerArray
        Observation of the correspondence graph behind each observation of the
        positioning, (M,).
    observation_points : IntegerArray
        Positioned point of each observation of the positioning, (M,).
    point_tracks : IntegerArray
        Track of each positioned point, (Q,).
    """

    positions: GlobalPositions
    observations: IndexArray
    observation_points: IntegerArray
    point_tracks: IntegerArray

    def component_images(self, minimum_size: int) -> list[IntegerArray]:
        """
        Return the images of each rigid component of at least ``minimum_size``, largest first.

        Parameters
        ----------
        minimum_size : int
            Fewest images of a returned component.
        """
        positions = self.positions
        labels = ComponentRanking.ranked(
            np.where(
                positions.is_camera_determined, positions.camera_component_indices, -1
            )
        )
        sizes = np.bincount(labels[labels >= 0], minlength=1)
        order = np.argsort(labels, kind="stable").astype(np.int64)
        counts: list[int] = sizes.tolist()
        # Components follow the unassigned images in the sorted order; the
        # last start, the total, has no component and is cut off by zip.
        starts = itertools.accumulate(counts, initial=int(np.count_nonzero(labels < 0)))
        return [
            order[start : start + count]
            for count, start in zip(counts, starts, strict=False)
            if count >= minimum_size
        ]
