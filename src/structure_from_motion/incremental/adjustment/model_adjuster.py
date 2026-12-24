from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IndexArray, IntegerArray
from bundle_adjustment import (
    BundleAdjuster,
    IntrinsicTie,
    Observations,
    ParameterMask,
    Reconstruction,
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
        is_shared = np.zeros(table.track_count, dtype=np.bool_)
        is_shared[table.track_indices[own[state.is_used[own]]]] = True
        sharing = state.is_used & is_shared[table.track_indices]
        counts = np.bincount(
            table.image_indices[sharing], minlength=state.graph.image_count
        )
        counts[image] = 0
        order = np.argsort(-counts, kind="stable")
        neighbors = order[: self.parameters.local_image_count]
        neighbors = neighbors[counts[neighbors] > 0]
        return np.concatenate([[image], neighbors]).astype(np.int64)

    def adjust_local(self, state: ModelState, image: int) -> IntegerArray:
        """
        Adjust the local images of ``image`` and the points they see.

        Returns
        -------
        IntegerArray
            The adjusted tracks.
        """
        free_images = self.local_images(state, image)
        table = state.graph.observations
        is_free = np.zeros(state.graph.image_count, dtype=np.bool_)
        is_free[free_images] = True
        is_track_adjusted = np.zeros(table.track_count, dtype=np.bool_)
        is_track_adjusted[
            table.track_indices[state.is_used & is_free[table.image_indices]]
        ] = True
        observations = np.flatnonzero(
            state.is_used & is_track_adjusted[table.track_indices]
        )
        self._adjust(
            state,
            observations,
            is_free,
            self.parameters.local_adjuster,
            self.parameters.intrinsic_refinement.is_refined_locally,
        )
        return np.flatnonzero(is_track_adjusted)

    def adjust_global(self, state: ModelState) -> None:
        """Adjust every registered image and every point of the model."""
        self._adjust(
            state,
            np.flatnonzero(state.is_used),
            state.is_registered.copy(),
            self.parameters.global_adjuster,
            True,
        )

    def _adjust(
        self,
        state: ModelState,
        observations: IndexArray,
        is_free: BoolArray,
        adjuster: BundleAdjuster,
        is_intrinsic_refinable: bool,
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
        refined = self._refined_intrinsics(state, is_intrinsic_refinable)
        refinement = self.parameters.intrinsic_refinement
        ties = [
            IntrinsicTie(intrinsic=index, parameters=parameters)
            for index in np.flatnonzero(refined).tolist()
            for parameters in refinement.tied_parameters(
                state.intrinsics[index].camera_model
            )
        ]
        free_rotations, free_centers = self._free_poses(state, images, is_free[images])
        mask = ParameterMask(
            rotations=free_rotations,
            centers=free_centers,
            intrinsics=[
                refinement.mask(intrinsic.camera_model)
                if is_refined
                else np.zeros(
                    len(intrinsic.camera_model.parameter_names()), dtype=np.bool_
                )
                for is_refined, intrinsic in zip(
                    cast(list[bool], refined.tolist()), state.intrinsics, strict=True
                )
            ],
            points=np.ones(len(tracks), dtype=np.bool_),
            intrinsic_ties=ties,
        )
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
        for index in np.flatnonzero(refined).tolist():
            state.set_intrinsic(index, adjusted.intrinsics[index])
        state.discard(observations[~result.is_used])

    def _refined_intrinsics(self, state: ModelState, is_refinable: bool) -> BoolArray:
        # Intrinsics with enough registered images to be refined.
        refinement = self.parameters.intrinsic_refinement
        intrinsic_count = len(state.intrinsics)
        if not (is_refinable and refinement.is_any_refined):
            return np.zeros(intrinsic_count, dtype=np.bool_)
        counts = np.bincount(
            state.graph.keypoints.image_intrinsics[state.is_registered],
            minlength=intrinsic_count,
        )
        return counts >= refinement.minimum_image_count

    @staticmethod
    def _free_poses(
        state: ModelState, images: IntegerArray, is_free: BoolArray
    ) -> tuple[BoolArray, BoolArray]:
        # Free the rotations and centers of the free images, fixing just enough to
        # remove the similarity gauge when fewer than two fixed images anchor it:
        # the pose of the earliest registered free image when none is fixed, and
        # the center coordinate of the next one farthest from the anchor.
        rotations = is_free.copy()
        centers = np.repeat(is_free[:, np.newaxis], 3, axis=1)
        fixed_count = int(np.count_nonzero(~is_free))
        if fixed_count >= 2:
            return (rotations, centers)
        rank = {
            image: position for position, image in enumerate(state.registration_order)
        }
        image_list = cast(list[int], images.tolist())
        free_positions = sorted(
            np.flatnonzero(is_free).tolist(),
            key=lambda position: rank[image_list[position]],
        )
        if fixed_count == 0:
            if len(free_positions) < 2:
                return (rotations, centers)
            anchor = free_positions.pop(0)
            rotations[anchor] = False
            centers[anchor] = False
        else:
            anchor = np.flatnonzero(~is_free).tolist()[0]
        if not free_positions:
            return (rotations, centers)
        scale = free_positions[0]
        camera_centers = state.camera_centers[images]
        offset = camera_centers[[scale]] - camera_centers[[anchor]]
        centers[scale, int(np.argmax(np.abs(offset)))] = False
        return (rotations, centers)
