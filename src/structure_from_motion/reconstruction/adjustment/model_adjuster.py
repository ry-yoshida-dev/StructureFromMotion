from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray, IntegerArray
from bundle_adjustment import (
    BundleAdjuster,
    Observations,
    ParameterMask,
    Reconstruction,
    TrivialLoss,
)
from camera_parameter import CoordinateHandedness, SingleExtrinsic
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix

from ..model import ModelState
from .parameters import AdjustmentParameters


@dataclass(frozen=True)
class ModelAdjuster:
    """
    Run bundle adjustment on a model: around a new image, or on all of it.

    The used observations of the adjusted points form the problem; images that
    observe those points but are not adjusted keep their poses fixed and anchor
    the gauge. Observations that the adjustment leaves out, such as points that
    cross a camera plane, stop being used.

    Parameters
    ----------
    parameters : AdjustmentParameters, optional
        Adjusters, local image count, and intrinsic refinement.
    """

    parameters: AdjustmentParameters = field(default_factory=AdjustmentParameters)

    def local_images(self, state: ModelState, image: int) -> IntegerArray:
        """
        Return ``image`` and the registered images sharing the most points with it.

        Returns
        -------
        IntegerArray
            Up to ``local_image_count + 1`` images, ``image`` first.
        """
        table = state.graph.observations
        own = table.of_image(image)
        shared = table.of_tracks(table.track_indices[own[state.is_used[own]]])
        counts = np.bincount(
            table.image_indices[shared[state.is_used[shared]]],
            minlength=state.graph.image_count,
        )
        counts[image] = 0
        order = np.argsort(-counts, kind="stable")
        neighbors = order[: self.parameters.local_image_count]
        neighbors = neighbors[counts[neighbors] > 0]
        return np.concatenate([[image], neighbors]).astype(np.int64)

    def adjust_local(
        self, state: ModelState, image: int, round_index: int = 0
    ) -> IntegerArray:
        """
        Adjust the local images of ``image`` and the points they see.

        Parameters
        ----------
        state : ModelState
            The growing model.
        image : int
            The image registered last.
        round_index : int, default 0
            Index of the local round, after the first of which the loss may turn
            to least squares (see ``is_local_loss_robust_once``).

        Returns
        -------
        IntegerArray
            The adjusted tracks.
        """
        free_images = self.local_images(state, image)
        table = state.graph.observations
        is_free = np.zeros(state.graph.image_count, dtype=np.bool_)
        is_free[free_images] = True
        seen = table.of_images(free_images)
        tracks = np.unique(table.track_indices[seen[state.is_used[seen]]])
        candidates = table.of_tracks(tracks)
        adjuster = self.parameters.local_adjuster
        if round_index > 0 and self.parameters.is_local_loss_robust_once:
            adjuster = dataclasses.replace(adjuster, loss=TrivialLoss())
        self._adjust(state, candidates[state.is_used[candidates]], is_free, adjuster)
        return tracks

    def adjust_global(self, state: ModelState) -> None:
        """Adjust every registered image and every point of the model."""
        self._adjust(
            state,
            np.flatnonzero(state.is_used),
            state.is_registered.copy(),
            self.global_adjuster(state.registered_count),
        )

    def adjust_points(self, state: ModelState) -> None:
        """
        Adjust every point of the model with the poses and intrinsics held.

        COLMAP's re-triangulation in GLOMAP adjusts so, with the global
        adjuster, between rounds of completing and filtering the tracks.
        """
        self._adjust(
            state,
            np.flatnonzero(state.is_used),
            np.zeros(state.graph.image_count, dtype=np.bool_),
            self.global_adjuster(state.registered_count),
        )

    def global_adjuster(self, registered_count: int) -> BundleAdjuster:
        """
        Return the adjuster of global adjustment of a model of ``registered_count`` images.

        Below ``small_model_image_count`` images, as in COLMAP's
        ``IncrementalMapper::AdjustGlobalBundle``, the function, parameter, and
        gradient tolerances are divided by 10 and the iteration limits doubled
        (COLMAP raises ``max_linear_solver_iterations`` from 100 to 200): a
        small model is cheap to adjust, and its errors still steer every image
        registered later.
        """
        adjuster = self.parameters.global_adjuster
        if registered_count >= self.parameters.small_model_image_count:
            return adjuster
        return dataclasses.replace(
            adjuster,
            function_tolerance=adjuster.function_tolerance / 10.0,
            parameter_tolerance=adjuster.parameter_tolerance / 10.0,
            gradient_tolerance=adjuster.gradient_tolerance / 10.0,
            max_iterations=2 * adjuster.max_iterations,
            max_linear_iterations=2 * adjuster.max_linear_iterations,
        )

    def _adjust(
        self,
        state: ModelState,
        observations: IndexArray,
        is_free: BoolArray,
        adjuster: BundleAdjuster,
    ) -> None:
        if len(observations) == 0:
            return
        table = state.graph.observations
        keypoints = state.graph.keypoints
        image_indices = table.image_indices[observations]
        track_indices = table.track_indices[observations]
        images, image_positions = np.unique(image_indices, return_inverse=True)
        tracks, point_positions = np.unique(track_indices, return_inverse=True)
        rotations = cast(list[Float64Array], list(state.rotations[images]))
        translations = cast(list[Float64Array], list(state.translations[images]))
        extrinsics = [
            SingleExtrinsic(
                rotation=SingleHandedRotation(
                    rotation=RotationMatrix(value=rotations[position]),
                    coordinate_handedness=CoordinateHandedness.RIGHT,
                ),
                translation=translations[position],
            )
            for position in range(len(images))
        ]
        reconstruction = Reconstruction(
            intrinsics=state.intrinsics,
            extrinsics=extrinsics,
            intrinsic_indices=keypoints.image_intrinsics[images],
            points=state.points[tracks],
        )
        rows = table.keypoint_rows[observations]
        problem = Observations(
            image_indices=image_positions,
            point_indices=point_positions,
            pixels=keypoints.pixels[rows],
            covariances=keypoints.covariances[rows],
        )
        is_refined = self._refined_intrinsics(state, is_free)
        mask = self._mask(state, reconstruction, images, is_free[images], is_refined)
        result = adjuster.adjust(reconstruction, problem, mask)
        adjusted = result.reconstruction
        free_positions = np.flatnonzero(is_free[images])
        free_extrinsics = [
            adjusted.extrinsics[position] for position in free_positions.tolist()
        ]
        state.set_poses(
            images[free_positions],
            np.array(
                [extrinsic.rotation_matrix for extrinsic in free_extrinsics],
                dtype=np.float64,
            ).reshape(-1, 3, 3),
            np.array(
                [extrinsic.translation for extrinsic in free_extrinsics],
                dtype=np.float64,
            ).reshape(-1, 3),
        )
        state.set_points(tracks, np.asarray(adjusted.points, dtype=np.float64))
        for index in np.flatnonzero(is_refined).tolist():
            state.set_intrinsic(index, adjusted.intrinsics[index])
        state.discard(observations[~result.is_used])

    def _refined_intrinsics(self, state: ModelState, is_free: BoolArray) -> BoolArray:
        # Intrinsics with enough registered images, all of them adjusted.
        refinement = self.parameters.intrinsic_refinement
        intrinsic_count = len(state.intrinsics)
        image_intrinsics = state.graph.keypoints.image_intrinsics
        registered = np.bincount(
            image_intrinsics[state.is_registered], minlength=intrinsic_count
        )
        fixed = np.bincount(
            image_intrinsics[state.is_registered & ~is_free], minlength=intrinsic_count
        )
        return (registered >= refinement.minimum_image_count) & np.equal(fixed, 0)

    def _mask(
        self,
        state: ModelState,
        reconstruction: Reconstruction[RotationMatrix],
        images: IntegerArray,
        is_free: BoolArray,
        is_refined: BoolArray,
    ) -> ParameterMask:
        # Free the free images, the refined intrinsic parameters, and every point.
        # When fewer than two fixed images anchor the similarity gauge, it is fixed
        # by the pose of the fixed image, or of the earliest registered free image,
        # and one center coordinate of the next free image.
        refinement = self.parameters.intrinsic_refinement
        refined: list[int] = np.flatnonzero(is_refined).tolist()
        fixed_intrinsics: list[int] = np.flatnonzero(~is_refined).tolist()
        models = [state.intrinsics[index].camera_model for index in refined]
        fixed_parameters = {
            index: refinement.fixed_parameters(model)
            for index, model in zip(refined, models, strict=True)
        }
        tied_parameters = {
            index: refinement.tied_parameters(model)
            for index, model in zip(refined, models, strict=True)
        }
        fixed_positions: list[int] = np.flatnonzero(~is_free).tolist()
        if len(fixed_positions) >= 2:
            return ParameterMask.create(
                reconstruction,
                fixed_poses=fixed_positions,
                fixed_intrinsics=fixed_intrinsics,
                fixed_intrinsic_parameters=fixed_parameters,
                tied_intrinsic_parameters=tied_parameters,
            )
        rank = {
            image: position for position, image in enumerate(state.registration_order)
        }
        image_list = cast(list[int], images.tolist())
        free_positions = sorted(
            np.flatnonzero(is_free).tolist(),
            key=lambda position: rank[image_list[position]],
        )
        gauge = fixed_positions + free_positions
        if len(gauge) < 2:
            return ParameterMask.create(
                reconstruction,
                fixed_poses=gauge,
                fixed_intrinsics=fixed_intrinsics,
                fixed_intrinsic_parameters=fixed_parameters,
                tied_intrinsic_parameters=tied_parameters,
            )
        return ParameterMask.fixing_gauge(
            reconstruction,
            reference_image=gauge[0],
            scale_image=gauge[1],
            fixed_intrinsics=fixed_intrinsics,
            fixed_intrinsic_parameters=fixed_parameters,
            tied_intrinsic_parameters=tied_parameters,
        )
