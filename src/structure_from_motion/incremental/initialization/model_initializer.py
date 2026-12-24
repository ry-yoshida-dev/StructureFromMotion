from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np

from ..adjustment import ModelAdjuster
from ..filtering import ObservationFilter
from ..state import ModelState
from ..triangulation import TrackTriangulator
from .parameters import InitializationParameters
from .rotation_loop_check import RotationLoopCheck


@dataclass(frozen=True)
class ModelInitializer:
    """
    Start a model from the best image pair that triangulates well.

    Candidate pairs are tried in the selector's order, skipping pairs whose
    rotation breaks the loops of the view graph: the first image is fixed
    at the origin and the second placed by the pair's relative pose, their shared
    tracks are triangulated, and the two views are adjusted and filtered. A pair
    is accepted when enough points remain at a wide enough median angle;
    otherwise the model is reset and the next pair tried.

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

    def initialize(self, state: ModelState, tried: set[int], relaxation: int) -> bool:
        """
        Register the first two images of an empty model.

        Parameters
        ----------
        state : ModelState
            An empty model.
        tried : set[int]
            Pairs already tried, which are skipped; tried pairs are added.
        relaxation : int
            Number of relaxations of the acceptance thresholds.

        Returns
        -------
        bool
            Whether a pair started the model; if not, the model stays empty.
        """
        selector = self.parameters.build_selector()
        loop_check = RotationLoopCheck(self.parameters.max_rotation_loop_error)
        minimum_count, minimum_angle = self.parameters.relaxed(relaxation)
        trials = 0
        candidates = selector.candidates(state.graph, state.is_available)
        for pair_index in cast(list[int], candidates.tolist()):
            if pair_index in tried:
                continue
            if trials == self.parameters.max_trial_count:
                break
            tried.add(pair_index)
            if not loop_check.is_consistent(state.graph, pair_index):
                continue
            trials += 1
            if self._start(state, pair_index, minimum_count, minimum_angle):
                return True
            state.reset()
        return False

    def _start(
        self,
        state: ModelState,
        pair_index: int,
        minimum_count: int,
        minimum_angle: float,
    ) -> bool:
        pair = state.graph.view_graph.pairs[pair_index]
        pose = pair.geometry.pose
        if pose is None:
            return False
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
        centers = state.camera_centers
        to_first = points - centers[[pair.first_image]]
        to_second = points - centers[[pair.second_image]]
        to_first /= np.linalg.norm(to_first, axis=-1, keepdims=True)
        to_second /= np.linalg.norm(to_second, axis=-1, keepdims=True)
        chords = np.linalg.norm(to_first - to_second, axis=-1)
        angles = 2.0 * np.arcsin(np.minimum(0.5 * chords, 1.0))
        return float(np.median(angles)) >= minimum_angle
