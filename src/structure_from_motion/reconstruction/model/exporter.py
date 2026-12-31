from __future__ import annotations

import numpy as np

from ...result import ReconstructedModel
from .reprojection_errors import ReprojectionErrors
from .state import ModelState


class ModelExporter:
    """Freeze the registered images and points of a model state."""

    @staticmethod
    def export(state: ModelState) -> ReconstructedModel:
        """Return the model's registered images, points, and used observations."""
        graph = state.graph
        table = graph.observations
        images = np.flatnonzero(state.is_registered)
        tracks = np.flatnonzero(state.is_triangulated)
        observations = np.flatnonzero(state.is_used)
        rows = table.keypoint_rows[observations]
        return ReconstructedModel(
            intrinsics=tuple(state.intrinsics),
            image_indices=images,
            intrinsic_indices=graph.keypoints.image_intrinsics[images].copy(),
            rotations=state.rotations[images].copy(),
            translations=state.translations[images].copy(),
            points=state.points[tracks].copy(),
            point_tracks=tracks,
            observation_images=np.searchsorted(
                images, table.image_indices[observations]
            ),
            observation_keypoints=table.keypoint_indices[observations].copy(),
            observation_points=np.searchsorted(
                tracks, table.track_indices[observations]
            ),
            observation_pixels=graph.keypoints.pixels[rows].copy(),
            observation_covariances=graph.keypoints.covariances[rows].copy(),
            reprojection_errors=ReprojectionErrors.compute_used(state, observations),
        )
