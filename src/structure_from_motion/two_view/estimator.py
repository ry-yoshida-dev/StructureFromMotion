from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray
from multi_view_geometry import (
    EpipolarResidualCalculator,
    Pose,
    RayPairs,
    RayTriangulator,
    ViewRays,
)
from rotation import RotationMatrix
from sample_consensus import SACRunner
from view_graph import ImagePair, ViewGraph

from ..features import AngularResolution, KeypointTable, MatchedImages
from .configuration import TwoViewConfiguration
from .geometry import TwoViewGeometry
from .parameters import TwoViewParameters


@dataclass(frozen=True)
class TwoViewEstimator:
    """
    Verify the matches of image pairs by their relative pose.

    The matched keypoints are unprojected to rays, so any camera model works. A
    relative pose is fitted by sample consensus; the inliers are triangulated to
    measure their angles, and a rotation fitted to them by the Kabsch algorithm
    tells a pure rotation from a pose with a baseline.

    Parameters
    ----------
    parameters : TwoViewParameters, optional
        Settings of the verification.
    """

    parameters: TwoViewParameters = field(default_factory=TwoViewParameters)

    def estimate(
        self,
        images: MatchedImages,
        keypoints: KeypointTable,
        rays: Float64Array,
        is_ray_valid: BoolArray,
    ) -> ViewGraph[TwoViewGeometry]:
        """
        Verify every pair of ``images``.

        Parameters
        ----------
        images : MatchedImages
            Images, intrinsics, and putative matches.
        keypoints : KeypointTable
            The keypoints of ``images``.
        rays : Float64Array
            Unit ray of each keypoint row, with shape (R, 3).
        is_ray_valid : BoolArray
            Whether each keypoint lies in the domain of its camera model, (R,).

        Returns
        -------
        ViewGraph[TwoViewGeometry]
            Every pair with its geometry and only its inlier matches and scores.
        """
        resolutions = AngularResolution.of(images.intrinsics)[
            keypoints.image_intrinsics
        ]
        runners: dict[float, SACRunner[RayPairs, Pose]] = {}
        pairs: list[ImagePair[TwoViewGeometry]] = []
        offsets = cast(list[int], keypoints.offsets.tolist())
        image_resolutions = cast(list[float], resolutions.tolist())
        for pair in images.matches.pairs:
            first_rows = offsets[pair.first_image] + pair.matches[:, 0]
            second_rows = offsets[pair.second_image] + pair.matches[:, 1]
            usable = np.flatnonzero(
                is_ray_valid[first_rows] & is_ray_valid[second_rows]
            )
            threshold = (
                self.parameters.max_error_pixels
                * 0.5
                * (
                    image_resolutions[pair.first_image]
                    + image_resolutions[pair.second_image]
                )
            )
            scores = (
                np.asarray(pair.match_scores[usable], dtype=np.float64)
                if pair.match_scores is not None
                else None
            )
            if threshold not in runners:
                runners[threshold] = self.runner(threshold)
            geometry, inliers = self.verify(
                rays[first_rows[usable]],
                rays[second_rows[usable]],
                runners[threshold],
                threshold,
                scores,
            )
            kept = usable[inliers]
            pairs.append(
                ImagePair(
                    pair.first_image,
                    pair.second_image,
                    pair.matches[kept],
                    geometry,
                    pair.match_scores[kept] if pair.match_scores is not None else None,
                )
            )
        return ViewGraph(images.image_count, pairs)

    def runner(self, threshold: float) -> SACRunner[RayPairs, Pose]:
        """
        Return the sample consensus runner of the relative pose for a threshold.

        Parameters
        ----------
        threshold : float
            Largest angular epipolar error of an inlier, in radians.
        """
        parameters = self.parameters
        return parameters.consensus.runner(
            parameters.method.solver(parameters.distance),
            EpipolarResidualCalculator(distance=parameters.distance),
            threshold,
        )

    def verify(
        self,
        first_rays: Float64Array,
        second_rays: Float64Array,
        runner: SACRunner[RayPairs, Pose],
        threshold: float,
        scores: Float64Array | None,
    ) -> tuple[TwoViewGeometry, IndexArray]:
        """
        Verify the matched rays of one pair.

        Parameters
        ----------
        first_rays, second_rays : Float64Array
            Unit rays of the matches in each camera frame, with shape (M, 3).
        runner : SACRunner[RayPairs, Pose]
            Runner of :meth:`runner` for ``threshold``.
        threshold : float
            Largest angular epipolar error of an inlier, in radians.
        scores : Float64Array or None
            Match scores with shape (M,), higher for more reliable matches, which
            rank the matches for PROSAC.

        Returns
        -------
        tuple[TwoViewGeometry, IndexArray]
            The geometry and the indices of the inlier matches, ascending; none
            when the pair is degenerate.
        """
        parameters = self.parameters
        count = len(first_rays)
        degenerate = (
            TwoViewGeometry(
                configuration=TwoViewConfiguration.DEGENERATE,
                pose=None,
                inlier_count=0,
                median_triangulation_angle=0.0,
                rotation_inlier_ratio=0.0,
            ),
            np.empty(0, dtype=np.intp),
        )
        if count < parameters.minimum_inlier_count:
            return degenerate
        # PROSAC samples the rows in their order: the best scores first.
        order = (
            np.argsort(-scores, kind="stable")
            if scores is not None
            else np.arange(count, dtype=np.intp)
        )
        result = runner.run(RayPairs(first_rays[order], second_rays[order]))
        inliers = np.sort(order[result.is_inlier])
        if (
            len(inliers) < parameters.minimum_inlier_count
            or len(inliers) < parameters.minimum_inlier_ratio * count
        ):
            return degenerate
        pose = result.model
        angle = self._median_triangulation_angle(
            pose, first_rays[inliers], second_rays[inliers]
        )
        rotation_ratio = self._rotation_inlier_ratio(
            first_rays[inliers], second_rays[inliers], threshold
        )
        is_panoramic = (
            rotation_ratio >= parameters.panoramic_inlier_ratio
            or angle < parameters.minimum_triangulation_angle
        )
        configuration = (
            TwoViewConfiguration.PANORAMIC
            if is_panoramic
            else TwoViewConfiguration.CALIBRATED
        )
        return (
            TwoViewGeometry(
                configuration=configuration,
                pose=pose,
                inlier_count=len(inliers),
                median_triangulation_angle=angle,
                rotation_inlier_ratio=rotation_ratio,
            ),
            inliers,
        )

    def _median_triangulation_angle(
        self, pose: Pose, first_rays: Float64Array, second_rays: Float64Array
    ) -> float:
        # Intersect the rays in the first camera's frame and take the median angle
        # of the points in front of both cameras.
        count = len(first_rays)
        centers = np.zeros((2 * count, 3))
        centers[count:] = pose.center
        directions = np.concatenate([first_rays, second_rays @ pose.rotation_matrix])
        triangulated = RayTriangulator(
            method=self.parameters.triangulation_method
        ).triangulate(
            ViewRays(centers, directions), np.tile(np.arange(count), 2), count
        )
        angles = triangulated.triangulation_angles[triangulated.is_valid]
        return float(np.median(angles)) if len(angles) > 0 else 0.0

    @staticmethod
    def _rotation_inlier_ratio(
        first_rays: Float64Array, second_rays: Float64Array, threshold: float
    ) -> float:
        # The Kabsch rotation of the first rays onto the second explains the matches
        # of a pure rotation within the threshold.
        rotation = RotationMatrix.align_vectors(first_rays, second_rays)
        rotated = first_rays @ np.asarray(rotation.rotation_matrix, dtype=np.float64).T
        chords = np.linalg.norm(rotated - second_rays, axis=-1)
        angles = 2.0 * np.arcsin(np.minimum(0.5 * chords, 1.0))
        return float(np.mean(angles <= threshold))
