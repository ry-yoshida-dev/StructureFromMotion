from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray
from multi_view_geometry import (
    EpipolarResidualCalculator,
    HomographyPoseExtractor,
    HomographyResidualCalculator,
    HomographySolver,
    Pose,
    RayHomography,
    RayPairs,
    RayTriangulator,
    ViewRays,
)
from rotation import RotationMatrix
from sample_consensus import ConsensusResult, TerminationCriterion
from view_graph import ImagePair, ViewGraph

from ..features import AngularResolution, KeypointTable, MatchedImages
from .configuration import TwoViewConfiguration
from .geometry import TwoViewGeometry
from .parameters import TwoViewParameters

_MINIMUM_ITERATION_COUNT = 20
"""Fewest samples that may be drawn: noise spoils about a fifth of the all-inlier ones."""


@dataclass(frozen=True)
class TwoViewEstimator:
    """
    Verify the matches of image pairs by their relative pose, as COLMAP does.

    The matched keypoints are unprojected to rays, so any camera model works. An
    essential matrix and a homography are fitted to the same matches by sample
    consensus. When the homography explains nearly all the inliers of the
    essential matrix, the pair is panoramic if the baseline of the homography is
    within the noise, and planar otherwise, with its poses from the decomposition
    of the homography; else the pair is calibrated, with the pose of the essential
    matrix. A planar pair keeps the larger of the inlier sets of the two models,
    as COLMAP does, so that the matches off the plane join tracks too; a
    panoramic pair keeps those of the homography. The inliers are triangulated to measure their angles. Finally, the
    two-fold ambiguity of planar pairs is resolved by the other pairs of the view
    graph.

    Parameters
    ----------
    parameters : TwoViewParameters, optional
        Settings of the verification.
    seed : int, default 0
        Seed of the random generator of every sample consensus run.
    """

    parameters: TwoViewParameters = field(default_factory=TwoViewParameters)
    seed: int = 0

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
        resolutions = AngularResolution.from_intrinsics(images.intrinsics)[
            keypoints.image_intrinsics
        ]
        offsets = cast(list[int], keypoints.offsets.tolist())
        image_resolutions = cast(list[float], resolutions.tolist())
        matches: list[IndexArray] = []
        match_counts: list[int] = []
        tasks: list[tuple[Float64Array, Float64Array, float, Float64Array | None]] = []
        for pair in images.matches.pairs:
            # Repeated matches would count twice as inliers: keep the first of each.
            _, firsts = cast(
                tuple[IndexArray, IndexArray],
                np.unique(pair.matches, axis=0, return_index=True),
            )
            rows = np.sort(firsts)
            first_rows = offsets[pair.first_image] + pair.matches[:, 0][rows]
            second_rows = offsets[pair.second_image] + pair.matches[:, 1][rows]
            usable = rows[is_ray_valid[first_rows] & is_ray_valid[second_rows]]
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
            matches.append(usable)
            match_counts.append(len(rows))
            tasks.append(
                (
                    rays[offsets[pair.first_image] + pair.matches[usable, 0]],
                    rays[offsets[pair.second_image] + pair.matches[usable, 1]],
                    threshold,
                    scores,
                )
            )
        results = self.parameters.execution.map(self._verify_task, tasks)
        pairs: list[ImagePair[TwoViewGeometry]] = []
        for pair, usable, match_count, (geometry, inliers) in zip(
            images.matches.pairs, matches, match_counts, results, strict=True
        ):
            kept = usable[inliers]
            pairs.append(
                ImagePair(
                    pair.first_image,
                    pair.second_image,
                    pair.matches[kept],
                    dataclasses.replace(geometry, match_count=match_count),
                    pair.match_scores[kept] if pair.match_scores is not None else None,
                )
            )
        return self.parameters.ambiguity_resolver.resolve(
            ViewGraph(images.image_count, pairs)
        )

    def _verify_task(
        self, task: tuple[Float64Array, Float64Array, float, Float64Array | None]
    ) -> tuple[TwoViewGeometry, IndexArray]:
        # Verify one pair from its packed arguments, for the executor.
        return self.verify(*task)

    def verify(
        self,
        first_rays: Float64Array,
        second_rays: Float64Array,
        threshold: float,
        scores: Float64Array | None,
    ) -> tuple[TwoViewGeometry, IndexArray]:
        """
        Verify the matched rays of one pair.

        Parameters
        ----------
        first_rays, second_rays : Float64Array
            Unit rays of the matches in each camera frame, with shape (M, 3).
        threshold : float
            Largest angular error of an inlier of either model, in radians.
        scores : Float64Array or None
            Match scores with shape (M,), higher for more reliable matches, which
            rank the matches for PROSAC.

        Returns
        -------
        tuple[TwoViewGeometry, IndexArray]
            The geometry, with its candidate poses unresolved, and the indices of
            the inlier matches, ascending: of the essential matrix for a planar
            pair when they outnumber those of the homography, which the
            geometry's inlier count still counts; none when the pair is
            degenerate.
        """
        parameters = self.parameters
        count = len(first_rays)
        no_inliers = np.empty(0, dtype=np.intp)
        if count < parameters.minimum_inlier_count:
            return (TwoViewGeometry.degenerate(), no_inliers)
        # PROSAC samples the rows in their order: the best scores first.
        order = (
            np.argsort(-scores, kind="stable")
            if scores is not None
            else np.arange(count, dtype=np.intp)
        )
        data = RayPairs(first_rays[order], second_rays[order])
        consensus = parameters.consensus
        minimum_count = max(
            parameters.minimum_inlier_count, parameters.minimum_inlier_ratio * count
        )
        solver = parameters.method.solver(parameters.distance)
        # The pair is kept only with the minimum count of inliers, so drawing stops
        # once a model with that many would have been found at the confidence: a
        # few hundred samples instead of thousands on pairs that are degenerate.
        essential = consensus.runner(
            solver,
            EpipolarResidualCalculator(distance=parameters.distance),
            threshold,
            self.seed,
            self._iterations_to_find(
                minimum_count, count, solver.sample_size, consensus.confidence
            ),
        ).try_run(data)
        essential_inliers = self._inliers(essential, order)
        is_essential = len(essential_inliers) >= minimum_count
        homography, homography_inliers = self._homography(
            first_rays,
            second_rays,
            order,
            essential_inliers if is_essential else None,
            threshold,
            minimum_count,
        )
        is_homography = len(homography_inliers) >= minimum_count
        ratio = (
            len(homography_inliers) / len(essential_inliers)
            if len(essential_inliers) > 0
            else np.inf
        )
        if (
            is_homography
            and homography is not None
            and (not is_essential or ratio > parameters.planar_inlier_ratio)
        ):
            planar = self._from_homography(
                homography.model,
                homography_inliers,
                first_rays,
                second_rays,
                threshold,
                ratio,
            )
            if planar is not None:
                # As COLMAP keeps the larger inlier set of its models, the
                # matches off the plane that the essential matrix explains stay;
                # a panoramic pair, whose essential matrix is undetermined,
                # keeps those of the homography.
                is_essential_larger = (
                    planar.configuration is TwoViewConfiguration.PLANAR
                    and len(essential_inliers) > len(homography_inliers)
                )
                return (
                    planar,
                    essential_inliers if is_essential_larger else homography_inliers,
                )
        if not is_essential or essential is None:
            return (TwoViewGeometry.degenerate(), no_inliers)
        pose = essential.model
        angle = self._median_triangulation_angle(
            pose, first_rays[essential_inliers], second_rays[essential_inliers]
        )
        baseline_ratio = (
            homography.model.baseline_ratio if homography is not None else 0.0
        )
        return (
            TwoViewGeometry(
                configuration=TwoViewConfiguration.CALIBRATED,
                candidate_poses=(pose,),
                candidate_triangulation_angles=(angle,),
                candidate_normals=np.empty((0, 3)),
                selected_pose_index=0,
                is_pose_resolved=True,
                inlier_count=len(essential_inliers),
                homography_inlier_ratio=ratio,
                baseline_ratio=baseline_ratio,
            ),
            essential_inliers,
        )

    def _from_homography(
        self,
        homography: RayHomography,
        inliers: IndexArray,
        first_rays: Float64Array,
        second_rays: Float64Array,
        threshold: float,
        ratio: float,
    ) -> TwoViewGeometry | None:
        # The panoramic or planar geometry of a homography, or None when no split
        # puts the inliers in front of the cameras.
        parameters = self.parameters
        first = first_rays[inliers]
        second = second_rays[inliers]
        extractor = HomographyPoseExtractor(
            method=parameters.decomposition_method,
            rotation_tolerance=parameters.pure_rotation_tolerance * threshold,
        )
        planar_poses = extractor.poses(homography, RayPairs(first, second))
        if not planar_poses:
            return None
        if planar_poses[0].is_pure_rotation:
            return TwoViewGeometry(
                configuration=TwoViewConfiguration.PANORAMIC,
                candidate_poses=(planar_poses[0].pose,),
                candidate_triangulation_angles=(0.0,),
                candidate_normals=np.empty((0, 3)),
                selected_pose_index=0,
                is_pose_resolved=True,
                inlier_count=len(inliers),
                homography_inlier_ratio=ratio,
                baseline_ratio=homography.baseline_ratio,
            )
        poses = tuple(self._unit_translation(planar.pose) for planar in planar_poses)
        return TwoViewGeometry(
            configuration=TwoViewConfiguration.PLANAR,
            candidate_poses=poses,
            candidate_triangulation_angles=tuple(
                self._median_triangulation_angle(pose, first, second) for pose in poses
            ),
            candidate_normals=np.array(
                [planar.normal for planar in planar_poses], dtype=np.float64
            ),
            selected_pose_index=0,
            is_pose_resolved=len(poses) <= 1,
            inlier_count=len(inliers),
            homography_inlier_ratio=ratio,
            baseline_ratio=homography.baseline_ratio,
        )

    def _homography(
        self,
        first_rays: Float64Array,
        second_rays: Float64Array,
        order: IndexArray,
        essential_inliers: IndexArray | None,
        threshold: float,
        minimum_count: float,
    ) -> tuple[ConsensusResult[RayHomography] | None, IndexArray]:
        # The homography of the matches and its inliers, ascending. Only the ratio
        # of its inliers to those of a valid essential matrix matters then, so it is
        # fitted to those inliers, and drawing stops once a homography explaining
        # the planar inlier ratio of them would have been found at the confidence:
        # a handful of samples instead of thousands on scenes that are not planar.
        # Without a valid essential matrix, only a homography with the minimum count
        # of inliers matters, and drawing stops once one would have been found.
        parameters = self.parameters
        consensus = parameters.homography_consensus
        solver = HomographySolver(distance=parameters.homography_distance)
        if essential_inliers is None:
            rows = order
            required = minimum_count
        else:
            is_inlier = np.zeros(len(first_rays), dtype=np.bool_)
            is_inlier[essential_inliers] = True
            rows = order[is_inlier[order]]
            required = parameters.planar_inlier_ratio * len(rows)
        if len(rows) < solver.sample_size:
            return (None, np.empty(0, dtype=np.intp))
        homography = consensus.runner(
            solver,
            HomographyResidualCalculator(distance=parameters.homography_distance),
            threshold,
            self.seed,
            self._iterations_to_find(
                required, len(rows), solver.sample_size, consensus.confidence
            ),
        ).try_run(RayPairs(first_rays[rows], second_rays[rows]))
        return (homography, self._inliers(homography, rows))

    @staticmethod
    def _iterations_to_find(
        inlier_count: float, row_count: int, sample_size: int, confidence: float
    ) -> int | None:
        # Samples after which a model with ``inlier_count`` inliers among the rows
        # would have been drawn from an all-inlier sample at the confidence, but
        # not below the minimum, since a sample of noisy inliers may miss some of
        # the others; None when no sample can be all-inlier.
        probability = float(
            TerminationCriterion.all_inlier_probability(
                np.array(math.ceil(inlier_count), dtype=np.float64),
                np.array(row_count, dtype=np.float64),
                sample_size,
            )
        )
        if probability <= 0.0:
            return None
        if probability >= 1.0:
            return _MINIMUM_ITERATION_COUNT
        return max(
            _MINIMUM_ITERATION_COUNT,
            math.ceil(math.log1p(-confidence) / math.log1p(-probability)),
        )

    @staticmethod
    def _inliers[ModelT](
        result: ConsensusResult[ModelT] | None, order: IndexArray
    ) -> IndexArray:
        # The inliers of a consensus result in the original order of the matches.
        if result is None:
            return np.empty(0, dtype=np.intp)
        return np.sort(order[result.is_inlier])

    @staticmethod
    def _unit_translation(pose: Pose) -> Pose:
        # The pose with its translation, in units of the plane distance, made unit.
        translation = np.asarray(pose.translation, dtype=np.float64)
        return Pose(
            rotation=RotationMatrix(value=pose.rotation_matrix),
            translation=translation / np.linalg.norm(translation),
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
