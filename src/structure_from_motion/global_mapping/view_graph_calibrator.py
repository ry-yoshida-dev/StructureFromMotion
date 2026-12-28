from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from camera_parameter import CameraModel, SingleIntrinsic
from multi_view_geometry import (
    EpipolarMatrixFitter,
    FivePointRelativePoseSolver,
    FocalCalibrator,
    Pose,
    RayPairs,
    RelativePoseSolver,
)
from view_graph import ImagePair, ViewGraph

from ..correspondence import CorrespondenceGraph
from ..two_view import TwoViewGeometry


@dataclass(frozen=True)
class ViewGraphCalibrator:
    """
    Focal lengths from the verified pairs, and the relative poses they imply, as GLOMAP calibrates.

    GLOMAP's ``ViewGraphCalibrator`` (step 1 of ``GlobalMapper::Solve``)
    refines the focal length of every camera without a known one from the
    fundamental matrices of its pairs, and its relative pose estimation (step
    2) then estimates each pair's relative pose anew with the new intrinsics.
    Here the fundamental matrix of a calibrated pair is the rank-two
    :class:`EpipolarMatrixFitter` of its inlier rays, mapped to pixels through the
    calibration that computed them; :class:`FocalCalibrator` refines one
    focal length per intrinsic, scaling both of its axes, where the pairs
    determine it; and the relative pose of each calibrated pair with a
    refined camera is refined on its inliers from the old one. Planar and
    panoramic pairs, whose homographies GLOMAP does not use either, keep
    their geometries.

    GLOMAP also marks the pairs whose residual stays above the calibrator's
    limit invalid, which drops them from everything that follows. Here that
    is optional and off: the residual is no measure of consistency when the
    optical axes nearly meet in one point, and on a ring of 60 cameras
    fixating one center 35 percent of the pairs exceed the limit at the true
    focal length. Dropping them kept 152 of its 240 pairs, and with three
    consistent wrong pairs in the graph the model then had a camera turned by
    180 degrees.

    Parameters
    ----------
    calibrator : FocalCalibrator, optional
        Refinement of the focal lengths, with GLOMAP's settings.
    relative_pose_solver : RelativePoseSolver, optional
        Refinement of the relative poses on the inliers with the new rays.
    minimum_inlier_count : int, default 30
        Fewest inliers of a pair used, GLOMAP's ``min_inlier_num``.
    is_inconsistent_pair_dropped : bool, default False
        Whether the pairs whose residual stays above the calibrator's limit
        are dropped, as GLOMAP does.

    Raises
    ------
    ValueError
        If the inlier count is below 8.
    """

    calibrator: FocalCalibrator = field(default_factory=FocalCalibrator)
    relative_pose_solver: RelativePoseSolver = field(
        default_factory=FivePointRelativePoseSolver
    )
    minimum_inlier_count: int = 30
    is_inconsistent_pair_dropped: bool = False

    def __post_init__(self) -> None:
        """Validate the inlier count."""
        if self.minimum_inlier_count < 8:
            raise ValueError(
                f"Invalid minimum inlier count: must be at least 8, got {self.minimum_inlier_count}."
            )

    def calibrate(self, graph: CorrespondenceGraph) -> CorrespondenceGraph:
        """
        Return the graph with calibrated intrinsics and the relative poses they imply.

        The graph is returned unchanged when every focal length is known, no
        pair is usable, or none is refined and no pair dropped.

        Parameters
        ----------
        graph : CorrespondenceGraph
            Verified pairs, keypoints, and the intrinsics to calibrate.
        """
        is_known = graph.is_focal_length_known
        if bool(np.all(is_known)):
            return graph
        pairs = graph.view_graph.pairs
        intrinsics = list(graph.intrinsics)
        image_intrinsics = graph.keypoints.image_intrinsics
        calibrations = np.array(
            [self._calibration(intrinsic.camera_model) for intrinsic in intrinsics]
        )
        inverses = np.linalg.inv(calibrations)
        used: list[int] = []
        matrices: list[Float64Array] = []
        for index, pair in enumerate(pairs):
            geometry = pair.geometry
            if (
                not geometry.configuration.is_translation_determined
                or geometry.is_planar
                or geometry.inlier_count < self.minimum_inlier_count
            ):
                continue
            first_rays, second_rays, is_valid = self._rays(graph, intrinsics, pair)
            if int(np.count_nonzero(is_valid)) < self.minimum_inlier_count:
                continue
            matrix = EpipolarMatrixFitter.fit(
                first_rays[is_valid], second_rays[is_valid]
            )
            first = inverses[image_intrinsics[pair.first_image]]
            second = inverses[image_intrinsics[pair.second_image]]
            used.append(index)
            matrices.append(second.T @ matrix @ first)
        if not used:
            return graph
        fundamentals = np.array(matrices, dtype=np.float64)
        image_pairs = graph.view_graph.image_pairs[np.array(used, dtype=np.int64)]
        result = self.calibrator.calibrate(
            fundamentals,
            image_intrinsics[image_pairs].astype(np.int64),
            calibrations[:, :2, 2],
            calibrations[:, 0, 0],
            np.asarray(is_known, dtype=np.bool_),
        )
        ratios = cast(list[float], (result.focals / calibrations[:, 0, 0]).tolist())
        for index, ratio in enumerate(ratios):
            if result.is_refined[index]:
                intrinsics[index] = self._scaled(intrinsics[index], ratio)
        is_kept = np.ones(len(pairs), dtype=np.bool_)
        if self.is_inconsistent_pair_dropped:
            is_kept[np.array(used, dtype=np.int64)] = result.is_pair_consistent
        if not np.any(result.is_refined) and bool(np.all(is_kept)):
            return graph
        is_moved = result.is_refined[image_intrinsics]
        reposed = {
            index
            for index in used
            if is_moved[pairs[index].first_image] or is_moved[pairs[index].second_image]
        }
        rebuilt = [
            self._repose(graph, intrinsics, pair) if index in reposed else pair
            for index, pair in enumerate(pairs)
            if is_kept[index]
        ]
        return graph.rebuilt(ViewGraph(graph.image_count, rebuilt), intrinsics)

    @staticmethod
    def _calibration(model: CameraModel) -> Float64Array:
        # The square-pixel calibration of the model's focal length along x.
        fx = float(np.asarray(model.fx))
        return np.array(
            [
                [fx, 0.0, float(np.asarray(model.cx))],
                [0.0, fx, float(np.asarray(model.cy))],
                [0.0, 0.0, 1.0],
            ]
        )

    @staticmethod
    def _scaled(
        intrinsic: SingleIntrinsic[CameraModel], ratio: float
    ) -> SingleIntrinsic[CameraModel]:
        # Both focal lengths multiplied by the ratio, the aspect kept.
        model = intrinsic.camera_model
        names = model.parameter_names()
        parameters = np.array(model.parameters, dtype=np.float64, copy=True)
        for name in ("fx", "fy"):
            parameters[names.index(name)] *= ratio
        return intrinsic.with_camera_model(model.with_parameters(parameters))

    @staticmethod
    def _rays(
        graph: CorrespondenceGraph,
        intrinsics: list[SingleIntrinsic[CameraModel]],
        pair: ImagePair[TwoViewGeometry],
    ) -> tuple[Float64Array, Float64Array, BoolArray]:
        # The rays of the inlier matches in both images, and their validity.
        offsets = graph.keypoints.offsets
        matches = np.asarray(pair.matches, dtype=np.int64).reshape(-1, 2)
        rows: IntegerArray = np.concatenate(
            [
                offsets[pair.first_image] + matches[:, 0],
                offsets[pair.second_image] + matches[:, 1],
            ]
        )
        images = np.repeat(
            np.array([pair.first_image, pair.second_image], dtype=np.int64),
            len(matches),
        )
        rays, is_valid = graph.keypoints.rays(intrinsics, rows, images)
        count = len(matches)
        return (
            rays[:count],
            rays[count:],
            is_valid[:count] & is_valid[count:],
        )

    def _repose(
        self,
        graph: CorrespondenceGraph,
        intrinsics: list[SingleIntrinsic[CameraModel]],
        pair: ImagePair[TwoViewGeometry],
    ) -> ImagePair[TwoViewGeometry]:
        # The pair with its relative pose refined on its inliers' new rays.
        geometry = pair.geometry
        pose = geometry.pose
        first_rays, second_rays, is_valid = self._rays(graph, intrinsics, pair)
        if pose is None or int(np.count_nonzero(is_valid)) < 8:
            return pair
        solver = self.relative_pose_solver
        parameters = solver.solve_weighted(
            solver.to_rows(RayPairs(first_rays, second_rays)),
            is_valid.astype(np.float64),
            pose.parameters,
        )
        if parameters is None:
            return pair
        refined = Pose.from_parameters(parameters)
        return ImagePair(
            pair.first_image,
            pair.second_image,
            pair.matches,
            replace(geometry, candidate_poses=(refined,)),
            pair.match_scores,
        )
