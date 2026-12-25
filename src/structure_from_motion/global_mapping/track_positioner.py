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

    Raises
    ------
    ValueError
        If the angle is not positive and finite.
    """

    positioning: GlobalPositioningParameters = field(
        default_factory=GlobalPositioningParameters
    )
    max_angle_error: float = math.radians(1.0)

    def __post_init__(self) -> None:
        """Validate the angle."""
        if not (np.isfinite(self.max_angle_error) and self.max_angle_error > 0.0):
            raise ValueError(
                f"Invalid max angle error: must be positive and finite, got {self.max_angle_error}."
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
        point_keys, point_indices = np.unique(keys, return_inverse=True)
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
