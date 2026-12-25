from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from multi_view_geometry import (
    GlobalPositioner,
    GlobalPositioningParameters,
    ObservationRays,
)

from ..correspondence import CorrespondenceGraph
from ..reconstruction.model import ModelState
from .positioned_tracks import PositionedTracks
from .rotation_estimate import RotationEstimate


@dataclass(frozen=True)
class TrackPositioner:
    """
    Position the images and tracks from rotated rays, and start a model from a rigid component.

    The supported observations of images with an averaged rotation become world
    rays, which global positioning turns into camera centers and points
    (GLOMAP's ``GlobalPositioner``, step 5 of ``GlobalMapper::Solve``). A model
    then starts from the images of one rigid component of the result, with the
    points whose observations in it are within ``max_angle_error`` of their
    rays, GLOMAP's ``TrackFilter::FilterTracksByAngle``.

    Parameters
    ----------
    positioning : GlobalPositioningParameters, optional
        Settings of global positioning; the defaults position cameras and
        points jointly, as GLOMAP does.
    max_angle_error : float, default radians(1)
        Largest angle in radians between an observation's ray and its point seen
        from its camera for the observation to be used, GLOMAP's
        ``InlierThresholdOptions::max_angle_error`` for calibrated cameras.
    max_track_length : int, default 25
        Most observations of a point in the positioning. GLOMAP's
        ``max_num_view_per_track`` of 100 leaves longer tracks out; here a
        subset of their observations is kept, the first in an order of the
        images hashed per point, so that the subsets of different points mix
        the images as the tracks do. The cost of the solve grows with the
        square of the track lengths, and the other observations join the
        points after bundle adjustment. On 100 images whose 2500 points every
        image sees, 25 observations position in 2.2 seconds instead of 43 for
        100, with the same final errors; 10 take 0.4 seconds with errors 14
        percent larger.

    Raises
    ------
    ValueError
        If the angle is not positive and finite or the track length below 2.
    """

    positioning: GlobalPositioningParameters = field(
        default_factory=GlobalPositioningParameters
    )
    max_angle_error: float = math.radians(1.0)
    max_track_length: int = 25

    def __post_init__(self) -> None:
        """Validate the angle and the track length."""
        if not (np.isfinite(self.max_angle_error) and self.max_angle_error > 0.0):
            raise ValueError(
                f"Invalid max angle error: must be positive and finite, got {self.max_angle_error}."
            )
        if self.max_track_length < 2:
            raise ValueError(
                f"Invalid max track length: must be at least 2, got {self.max_track_length}."
            )

    def position(
        self,
        state: ModelState,
        estimate: RotationEstimate,
        is_supported: BoolArray,
    ) -> PositionedTracks:
        """
        Position every image with a rotation and the tracks its supported observations see.

        Parameters
        ----------
        state : ModelState
            An empty model on the correspondence graph, for its rays.
        estimate : RotationEstimate
            The averaged rotations and their components.
        is_supported : BoolArray
            Whether each observation is matched by a trusted pair, (O,).
        """
        graph: CorrespondenceGraph = state.graph
        table = graph.observations
        image_indices = table.image_indices
        components = estimate.image_components[image_indices]
        used = np.flatnonzero(is_supported & state.is_ray_valid & (components >= 0))
        component_count = max(estimate.component_count, 1)
        keys = table.track_indices[used] * component_count + components[used]
        # Within each point, observations in a pseudo-random order of their
        # images, of which the first ``max_track_length`` are kept: a subset of
        # long tracks that mixes the images as the full tracks do.
        order = np.lexsort((self._mixed(keys, image_indices[used]), keys))
        used, keys = used[order], keys[order]
        point_keys, starts, point_indices = np.unique(
            keys, return_index=True, return_inverse=True
        )
        ranks = np.arange(len(keys)) - starts[point_indices]
        is_kept = ranks < self.max_track_length
        used, point_indices = used[is_kept], point_indices[is_kept]
        rotations = estimate.rotations[image_indices[used]]
        rays = cast(Float64Array, np.einsum("nji,nj->ni", rotations, state.rays[used]))
        observations = ObservationRays(
            image_indices[used],
            point_indices,
            rays,
            graph.image_count,
            len(point_keys),
        )
        positions = GlobalPositioner(self.positioning).position(observations)
        return PositionedTracks(
            positions=positions,
            observations=used,
            observation_points=point_indices.astype(np.int64),
            point_tracks=(point_keys // component_count).astype(np.int64),
        )

    def seed(
        self,
        state: ModelState,
        positioned: PositionedTracks,
        estimate: RotationEstimate,
        images: IntegerArray,
    ) -> None:
        """
        Register ``images`` at their positions and add the points they agree on.

        A point is added when at least two observations from ``images`` are
        within the angle of its ray; those observations are used.

        Parameters
        ----------
        state : ModelState
            An empty model whose available images include ``images``.
        positioned : PositionedTracks
            The result of :meth:`position`.
        estimate : RotationEstimate
            The averaged rotations.
        images : IntegerArray
            The images of one rigid component.
        """
        positions = positioned.positions
        for image in cast(list[int], images.tolist()):
            rotation = cast(Float64Array, estimate.rotations[image])
            center = cast(Float64Array, positions.centers[image])
            state.register(image, rotation, -rotation @ center)
        is_member = np.zeros(state.graph.image_count, dtype=np.bool_)
        is_member[images] = True
        table = state.graph.observations
        points = positioned.observation_points
        is_kept = (
            is_member[table.image_indices[positioned.observations]]
            & positions.is_point_determined[points]
            & np.less_equal(positions.observation_residual_angles, self.max_angle_error)
        )
        counts = np.bincount(points[is_kept], minlength=len(positioned.point_tracks))
        is_point_kept = counts >= 2
        is_kept &= is_point_kept[points]
        kept_points = np.flatnonzero(is_point_kept)
        state.add_points(
            positioned.point_tracks[kept_points],
            positions.points[kept_points],
            positioned.observations[is_kept],
        )

    @staticmethod
    def _mixed(first: IntegerArray, second: IntegerArray) -> IntegerArray:
        # MurmurHash3's 64-bit finalizer of a pair of indices, which orders the
        # images differently for every point.
        values = first.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        values ^= second.astype(np.uint64)
        for multiplier in (0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53):
            values ^= values >> np.uint64(33)
            values *= np.uint64(multiplier)
        values ^= values >> np.uint64(33)
        return values.astype(np.int64)
