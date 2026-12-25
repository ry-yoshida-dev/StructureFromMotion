from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
from multi_view_geometry import Pose, TriangulationAngles
from view_graph import ImagePair

from ...reconstruction.adjustment import ModelAdjuster
from ...reconstruction.filtering import ObservationFilter
from ...reconstruction.model import ModelState
from ...reconstruction.triangulation import TrackTriangulator
from ...two_view import TwoViewGeometry
from .initialization_trials import InitializationTrials
from .parameters import InitializationParameters


@dataclass(frozen=True)
class ModelInitializer:
    """
    Start a model from the best image pair that triangulates well.

    Candidate pairs are tried in the selector's order, skipping pairs that move
    straight forward and planar pairs whose pose the other pairs of the view
    graph do not confirm (see
    :meth:`InitializationParameters.is_planar_pose_trusted`): the first image is
    fixed at the origin and the second placed by the pair's relative pose, their shared tracks are triangulated, and the two views
    are adjusted and filtered. A pair is accepted when enough points remain at a
    wide enough median angle; otherwise the model is reset and the next pair
    tried.

    Parameters
    ----------
    parameters : InitializationParameters, optional
        Selection method and acceptance thresholds.
    triangulator : TrackTriangulator, optional
        Triangulation of the shared tracks.
    adjuster : ModelAdjuster, optional
        Two-view bundle adjustment.
    observation_filter : ObservationFilter, optional
        Filtering after the adjustment.
    """

    parameters: InitializationParameters = field(
        default_factory=InitializationParameters
    )
    triangulator: TrackTriangulator = field(default_factory=TrackTriangulator)
    adjuster: ModelAdjuster = field(default_factory=ModelAdjuster)
    observation_filter: ObservationFilter = field(default_factory=ObservationFilter)

    def initialize(
        self, state: ModelState, trials: InitializationTrials, relaxation: int
    ) -> bool:
        """
        Register the first two images of an empty model.

        Parameters
        ----------
        state : ModelState
            An empty model.
        trials : InitializationTrials
            Candidates and images tried so far in this pass, which are skipped;
            tried candidates are recorded.
        relaxation : int
            Level of relaxation of the acceptance thresholds (see
            :meth:`InitializationParameters.relaxed`).

        Returns
        -------
        bool
            Whether a pair started the model; if not, the model stays empty.
        """
        parameters = self.parameters
        selector = parameters.build_selector()
        minimum_count, minimum_angle = parameters.relaxed(relaxation)
        is_forward_motion_limited = parameters.is_forward_motion_limited(relaxation)
        pairs = state.graph.view_graph.pairs
        trial_count = 0
        candidates = selector.candidates(state.graph, state.is_available)
        for pair_index in cast(list[int], candidates.tolist()):
            if trial_count == parameters.max_trial_count:
                break
            pair = pairs[pair_index]
            pose = pair.geometry.pose
            if pose is None or not trials.is_allowed(pair_index, pair.images):
                continue
            if is_forward_motion_limited and self._is_forward(pose):
                continue
            if not parameters.is_planar_pose_trusted(pair.geometry, relaxation):
                continue
            trials.record(pair_index, pair.images)
            trial_count += 1
            if self._start(state, pair, pose, minimum_count, minimum_angle):
                return True
            state.reset()
        return False

    def _is_forward(self, pose: Pose) -> bool:
        # Whether the unit translation points along the viewing direction.
        translation = np.asarray(pose.translation, dtype=np.float64)
        norm = float(np.linalg.norm(translation))
        if norm == 0.0:
            return False
        forward = np.abs(translation[2:]) / norm
        return bool(np.any(np.greater(forward, self.parameters.max_forward_motion)))

    def _start(
        self,
        state: ModelState,
        pair: ImagePair[TwoViewGeometry],
        pose: Pose,
        minimum_count: int,
        minimum_angle: float,
    ) -> bool:
        state.register(pair.first_image, np.eye(3), np.zeros(3))
        state.register(
            pair.second_image, pose.rotation_matrix, np.asarray(pose.translation)
        )
        table = state.graph.observations
        first = table.of_image(pair.first_image)
        second = table.of_image(pair.second_image)
        shared = np.intersect1d(table.track_indices[first], table.track_indices[second])
        _ = self.triangulator.create_points(
            state, shared, self.triangulator.parameters.creation_max_error_pixels
        )
        if state.point_count < minimum_count:
            return False
        self.adjuster.adjust_global(state)
        _ = self.observation_filter.filter(state)
        tracks = np.flatnonzero(state.is_triangulated)
        if len(tracks) < minimum_count:
            return False
        points = state.points[tracks]
        centers = state.camera_centers[[pair.first_image, pair.second_image]]
        directions = np.concatenate([points - centers[0], points - centers[1]])
        point_indices = np.tile(np.arange(len(tracks)), 2)
        angles = TriangulationAngles.largest(directions, point_indices, len(tracks))
        return float(np.median(angles)) >= minimum_angle
