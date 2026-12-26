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

    The observations of images with an averaged rotation become world rays, which global positioning turns into camera centers and points
    (GLOMAP's ``GlobalPositioner``, step 5 of ``GlobalMapper::Solve``). A model
    then starts from the images of one rigid component of the result, with the
    points whose observations in it are within ``max_angle_error`` of their
    rays, GLOMAP's ``TrackFilter::FilterTracksByAngle``, which doubles the
    angle for cameras whose focal length is not known.

    As GLOMAP's ``min_num_view_per_track`` of 3 does, the positioning's
    ``minimum_track_length`` of 3 leaves points seen by fewer than three
    positioned images out, and the re-triangulation of the refinement may add
    them later; a point that is positioned starts the model when two of its
    observations in the component are within the angle.

    Parameters
    ----------
    positioning : GlobalPositioningParameters, optional
        Settings of global positioning; the defaults position cameras and
        points jointly, as GLOMAP does.
    max_angle_error : float, default radians(1)
        Largest angle in radians between an observation's ray and its point seen
        from its camera for the observation to be used, GLOMAP's
        ``InlierThresholdOptions::max_angle_error`` for calibrated cameras.
    uncalibrated_angle_factor : float, default 2.0
        Multiple of the angle for the cameras whose focal length is not known,
        GLOMAP's 2.
    max_track_length : int, default 25
        Most observations of a point in the positioning, beyond those that
        keep an image's floor. GLOMAP's ``max_num_view_per_track`` of 100
        leaves longer tracks out; here a subset of their observations is kept,
        the first in an order of the images hashed per point, so that the
        subsets of different points mix the images as the tracks do. The cost
        of the solve grows with the square of the track lengths, and the other
        observations join the points after bundle adjustment. Measured on 100
        images whose 2500 points every image sees, 25 observations position
        about 20 times faster than 100 with the same final errors, and 10 a
        further 5 times faster with errors 14 percent larger.
    minimum_image_observation_count : int, default 50
        Fewest observations of an image kept in the positioning, or all of them
        when it has fewer: each image first keeps its observations of this
        many points, hashed per image, and the tracks are then filled up to
        ``max_track_length``. Without the floor, an image whose observations
        all lie on long tracks keeps about ``max_track_length / L`` of those of
        length ``L``, too few to position it.

    Raises
    ------
    ValueError
        If the angle is not positive and finite, its factor below 1, the track
        length below 2, or the observation count negative.
    """

    positioning: GlobalPositioningParameters = field(
        default_factory=GlobalPositioningParameters
    )
    max_angle_error: float = math.radians(1.0)
    uncalibrated_angle_factor: float = 2.0
    max_track_length: int = 25
    minimum_image_observation_count: int = 50

    def __post_init__(self) -> None:
        """Validate the angle and the track length."""
        if not (np.isfinite(self.max_angle_error) and self.max_angle_error > 0.0):
            raise ValueError(
                f"Invalid max angle error: must be positive and finite, got {self.max_angle_error}."
            )
        if not (
            np.isfinite(self.uncalibrated_angle_factor)
            and self.uncalibrated_angle_factor >= 1.0
        ):
            raise ValueError(
                f"Invalid uncalibrated angle factor: must be finite and at least 1, got {self.uncalibrated_angle_factor}."
            )
        if self.max_track_length < 2:
            raise ValueError(
                f"Invalid max track length: must be at least 2, got {self.max_track_length}."
            )
        if self.minimum_image_observation_count < 0:
            raise ValueError(
                f"Invalid minimum image observation count: must not be negative, got {self.minimum_image_observation_count}."
            )

    def position(
        self,
        state: ModelState,
        estimate: RotationEstimate,
    ) -> PositionedTracks:
        """
        Position every image with a rotation and the tracks it sees.

        Parameters
        ----------
        state : ModelState
            An empty model on the graph of the trusted pairs, for its rays.
        estimate : RotationEstimate
            The averaged rotations and their components.
        """
        graph: CorrespondenceGraph = state.graph
        table = graph.observations
        image_indices = table.image_indices
        components = estimate.image_components[image_indices]
        used = np.flatnonzero(state.is_ray_valid & (components >= 0))
        component_count = max(estimate.component_count, 1)
        keys = table.track_indices[used] * component_count + components[used]
        # Observations in a pseudo-random order of their points and images: each
        # image keeps its first ``minimum_image_observation_count``, and each
        # point then fills up to ``max_track_length`` with its first others, a
        # subset of long tracks that mixes the images as the full tracks do.
        hashes = self._mixed(keys, image_indices[used])
        is_floor = (
            self._ranks(image_indices[used], hashes)
            < self.minimum_image_observation_count
        )
        order = np.lexsort((hashes, ~is_floor, keys))
        used, keys, is_floor = used[order], keys[order], is_floor[order]
        point_keys, starts, point_indices = np.unique(
            keys, return_index=True, return_inverse=True
        )
        ranks = np.arange(len(keys)) - starts[point_indices]
        is_kept = is_floor | (ranks < self.max_track_length)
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
        within the angle of its ray, twice it in cameras whose focal length is
        not known; those observations are used.

        Parameters
        ----------
        state : ModelState
            An empty model whose available images include ``images``.
        positioned : PositionedTracks
            The result of :meth:`position`.
        estimate : RotationEstimate
            The averaged rotations.
        images : IntegerArray
            The images of one component of the positioning.
        """
        positions = positioned.positions
        for image in cast(list[int], images.tolist()):
            rotation = cast(Float64Array, estimate.rotations[image])
            center = cast(Float64Array, positions.centers[image])
            state.register(image, rotation, -rotation @ center)
        is_member = np.zeros(state.graph.image_count, dtype=np.bool_)
        is_member[images] = True
        observation_images = state.graph.observations.image_indices[
            positioned.observations
        ]
        points = positioned.observation_points
        is_kept = is_member[observation_images] & self.agreeing(state.graph, positioned)
        counts = np.bincount(points[is_kept], minlength=len(positioned.point_tracks))
        is_point_kept = counts >= 2
        is_kept &= is_point_kept[points]
        kept_points = np.flatnonzero(is_point_kept)
        state.add_points(
            positioned.point_tracks[kept_points],
            positions.points[kept_points],
            positioned.observations[is_kept],
        )

    def agreeing(
        self, graph: CorrespondenceGraph, positioned: PositionedTracks
    ) -> BoolArray:
        """
        Return whether each observation of the positioning agrees with its point, (M,).

        An observation agrees when its point is determined and within the
        angle of its ray, twice it in cameras whose focal length is not known.

        Parameters
        ----------
        graph : CorrespondenceGraph
            The graph whose observations were positioned.
        positioned : PositionedTracks
            The result of :meth:`position`.
        """
        positions = positioned.positions
        observation_images = graph.observations.image_indices[positioned.observations]
        is_known = graph.is_focal_length_known[
            graph.keypoints.image_intrinsics[observation_images]
        ]
        limits = np.where(
            is_known,
            self.max_angle_error,
            self.uncalibrated_angle_factor * self.max_angle_error,
        )
        return positions.is_point_determined[positioned.observation_points] & (
            np.less_equal(positions.observation_residual_angles, limits)
        )

    @staticmethod
    def _ranks(groups: IntegerArray, values: IntegerArray) -> IntegerArray:
        """Return the rank of each value within its group, from the smallest."""
        order = np.lexsort((values, groups))
        sorted_groups = groups[order]
        starts = np.searchsorted(sorted_groups, sorted_groups, side="left")
        ranks = np.empty(len(values), dtype=np.int64)
        ranks[order] = np.arange(len(values)) - starts
        return ranks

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
