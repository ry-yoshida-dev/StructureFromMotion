from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import Float64Array
from multi_view_geometry import (
    AlignmentConstraints,
    ClosedFormSimilarityEstimator,
    PointCorrespondences,
)

from structure_from_motion import ReconstructedModel

from .synthetic_scene import SyntheticScene


@dataclass(frozen=True)
class Accuracy:
    """
    Errors of a model against the ground truth after similarity alignment.

    The alignment is fitted to the camera centers and the points together by
    Umeyama's method.

    Attributes
    ----------
    max_rotation_error_degrees : float
        Largest camera rotation error.
    mean_rotation_error_degrees : float
        Mean camera rotation error.
    max_center_error : float
        Largest camera center error relative to the extent of the true centers.
    mean_center_error : float
        Mean relative camera center error.
    median_point_error : float
        Median point error relative to the extent of the true centers.
    """

    max_rotation_error_degrees: float
    mean_rotation_error_degrees: float
    max_center_error: float
    mean_center_error: float
    median_point_error: float

    @classmethod
    def from_model(cls, model: ReconstructedModel, scene: SyntheticScene) -> Accuracy:
        """Align ``model`` to the truth of its images and measure its errors."""
        images = model.image_indices
        true_centers = scene.camera_centers[images]
        # Align by the centers and the points together: centers alone leave the roll
        # about a straight camera path, such as forward motion, poorly determined.
        true_points = cls._true_points(model, scene)
        is_known = np.all(np.isfinite(true_points), axis=1)
        alignment = ClosedFormSimilarityEstimator().solve(
            PointCorrespondences.unweighted(
                np.concatenate([model.camera_centers, model.points[is_known]]),
                np.concatenate([true_centers, true_points[is_known]]),
            ),
            AlignmentConstraints(),
        )
        spread = np.linalg.norm(true_centers - np.mean(true_centers, axis=0), axis=1)
        extent = float(np.max(spread))
        center_errors = (
            np.linalg.norm(alignment.apply(model.camera_centers) - true_centers, axis=1)
            / extent
        )
        relative = (
            model.rotations
            @ alignment.rotation.T
            @ np.swapaxes(scene.rotations[images], -1, -2)
        )
        traces = cast(Float64Array, np.trace(relative, axis1=1, axis2=2))
        rotation_errors = cast(
            Float64Array,
            np.degrees(np.arccos(np.clip(0.5 * (traces - 1.0), -1.0, 1.0))),
        )
        point_errors = (
            np.linalg.norm(alignment.apply(model.points) - true_points, axis=1) / extent
        )
        return cls(
            max_rotation_error_degrees=float(np.max(rotation_errors)),
            mean_rotation_error_degrees=float(np.mean(rotation_errors)),
            max_center_error=float(np.max(center_errors)),
            mean_center_error=float(np.mean(center_errors)),
            median_point_error=float(np.nanmedian(point_errors)),
        )

    @staticmethod
    def _true_points(model: ReconstructedModel, scene: SyntheticScene) -> Float64Array:
        # The true point of each model point, from one of its observations.
        image_indices = cast(list[int], model.image_indices.tolist())
        images = cast(list[int], model.observation_images.tolist())
        keypoints = cast(list[int], model.observation_keypoints.tolist())
        owner_lists = [
            cast(list[int], owners.tolist()) for owners in scene.keypoint_points
        ]
        owners = np.array(
            [
                owner_lists[image_indices[image]][keypoint]
                for image, keypoint in zip(images, keypoints, strict=True)
            ],
            dtype=np.int64,
        )
        first = np.full(model.point_count, -1, dtype=np.int64)
        first[model.observation_points[::-1]] = owners[::-1]
        return np.where(
            np.greater_equal(first, 0)[:, np.newaxis],
            scene.points[np.maximum(first, 0)],
            np.nan,
        )
