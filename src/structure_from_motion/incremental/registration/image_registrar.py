from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from multi_view_geometry import (
    P3PSolver,
    PointRays,
    Pose,
    ReprojectionAngleResidualCalculator,
)
from sample_consensus import SACRunner

from ...reconstruction.model import ModelState
from .parameters import RegistrationParameters


@dataclass(frozen=True)
class ImageRegistrar:
    """
    Register an image by its absolute pose from the points it sees.

    The image's rays toward triangulated tracks and their points form 2D-3D
    correspondences, fitted by P3P in sample consensus with the points of the
    longest tracks sampled first, and refined on all inliers.

    Parameters
    ----------
    parameters : RegistrationParameters, optional
        Solver, thresholds, and sample consensus settings.
    seed : int, default 0
        Seed of the random generator of every sample consensus run.
    """

    parameters: RegistrationParameters = field(default_factory=RegistrationParameters)
    seed: int = 0

    def runner(self, threshold: float) -> SACRunner[PointRays, Pose]:
        """
        Return the sample consensus runner of the absolute pose for a threshold.

        Parameters
        ----------
        threshold : float
            Largest angle in radians between an inlier's ray and its point.
        """
        return self.parameters.consensus.runner(
            P3PSolver(method=self.parameters.method),
            ReprojectionAngleResidualCalculator(),
            threshold,
            self.seed,
        )

    def register(self, state: ModelState, image: int) -> bool:
        """
        Register ``image`` in the model with its inlier observations, or count a failure.

        Returns
        -------
        bool
            Whether the image was registered.
        """
        parameters = self.parameters
        table = state.graph.observations
        observations = table.of_image(image)
        tracks = table.track_indices[observations]
        is_visible = state.is_triangulated[tracks] & state.is_ray_valid[observations]
        observations = observations[is_visible]
        tracks = tracks[is_visible]
        if len(observations) < parameters.minimum_inlier_count:
            state.record_failure(image)
            return False
        # PROSAC samples the rows in their order: the longest tracks first.
        order = np.argsort(-state.used_counts[tracks], kind="stable")
        observations = observations[order]
        tracks = tracks[order]
        resolution = state.image_resolution(image)
        runner = self.runner(parameters.max_error_pixels * resolution)
        result = runner.try_run(
            PointRays(state.rays[observations], state.points[tracks])
        )
        if (
            result is None
            or result.inlier_count < parameters.minimum_inlier_count
            or result.inlier_count < parameters.minimum_inlier_ratio * len(observations)
        ):
            state.record_failure(image)
            return False
        state.register(
            image, result.model.rotation_matrix, np.asarray(result.model.translation)
        )
        # As COLMAP does, every inlier joins its point; local adjustment and
        # filtering then judge them at the tighter threshold of the model.
        state.use(observations[result.is_inlier])
        return True
