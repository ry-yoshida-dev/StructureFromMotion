from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import BoolArray, Float64Array, IntegerArray
from view_graph import ImagePair, ViewGraph

from structure_from_motion import ImageFeatures, MatchedImages

from .lens import Lens
from .synthetic_scene import SyntheticScene


@dataclass(frozen=True)
class RingScene:
    """
    A ring of cameras looking inward, with short tracks or a symmetric scene with wrong pairs.

    With ``track_lengths`` each point is seen by a run of consecutive cameras
    of a random length in the range, so tracks are short however long the ring.
    Without, the scene is symmetric under a half turn about the vertical axis,
    each camera sees the points within 70 degrees of its own azimuth, and every
    ``wrong_pair_step``-th camera of the first half is matched with the
    opposite camera through the symmetric twins of its points: a consistent
    wrong pair, as of a building with two identical sides.

    Parameters
    ----------
    image_count : int
        Number of cameras N.
    point_count : int
        Number of points, or of points of each half of the symmetric scene.
    neighbor_count : int
        Cameras on each side of a camera that it is matched with.
    track_lengths : tuple[int, int] or None
        Shortest and longest run of cameras that see a point, or None for the
        symmetric scene.
    wrong_pair_step : int
        Step between the cameras with a wrong pair in the symmetric scene; 0
        for none.
    given_focal_length : float or None
        Focal length of the intrinsic given to the pipeline, against the true
        700 pixels; None gives the true one.
    seed : int
        Seed of the generator.
    """

    image_count: int = 60
    point_count: int = 3000
    neighbor_count: int = 4
    track_lengths: tuple[int, int] | None = (3, 7)
    wrong_pair_step: int = 0
    given_focal_length: float | None = None
    seed: int = 0

    def generate(self) -> SyntheticScene:
        """Return the scene."""
        generator = np.random.default_rng(self.seed)
        count = self.image_count
        angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        twins: IntegerArray | None = None
        if self.track_lengths is None:
            centers = np.stack(
                [7.0 * np.cos(angles), 7.0 * np.sin(angles), np.full(count, 1.5)],
                axis=1,
            )
            targets = np.zeros((count, 3))
            half = generator.uniform(
                [-2.5, -2.5, -1.0], [2.5, 2.5, 1.0], (self.point_count, 3)
            )
            points = np.concatenate([half, half * np.array([-1.0, -1.0, 1.0])])
            indices = np.arange(self.point_count)
            twins = np.concatenate([indices + self.point_count, indices])
            azimuths = np.arctan2(points[:, 1], points[:, 0])
            offsets = np.abs(
                (azimuths[np.newaxis] - angles[:, np.newaxis] + np.pi) % (2.0 * np.pi)
                - np.pi
            )
            is_seen: BoolArray = np.less(offsets, math.radians(70.0))
        else:
            centers = np.stack(
                [
                    7.0 * np.cos(angles),
                    7.0 * np.sin(angles),
                    1.5 + 0.5 * np.sin(3.0 * angles),
                ],
                axis=1,
            )
            targets = generator.normal(0.0, 0.2, (count, 3))
            points = generator.uniform(-2.5, 2.5, (self.point_count, 3))
            starts = generator.integers(0, count, self.point_count)
            lengths = generator.integers(
                self.track_lengths[0], self.track_lengths[1] + 1, self.point_count
            )
            is_seen = np.zeros((count, self.point_count), dtype=np.bool_)
            for point, (start, length) in enumerate(
                zip(
                    cast(list[int], starts.tolist()),
                    cast(list[int], lengths.tolist()),
                    strict=True,
                )
            ):
                is_seen[(start + np.arange(length)) % count, point] = True
        rotations = self._rotations(centers, targets)
        translations = -(rotations @ centers[:, :, np.newaxis])[:, :, 0]
        intrinsic = Lens.PINHOLE.intrinsic()
        features, owners = self._keypoints(
            rotations, translations, points, is_seen, generator
        )
        pairs = [
            pair
            for first, second in self._neighbor_pairs()
            if (pair := self._pair(first, second, owners, None, generator)) is not None
        ]
        if twins is not None and self.wrong_pair_step > 0:
            for first in range(0, count // 2, self.wrong_pair_step):
                pair = self._pair(first, first + count // 2, owners, twins, generator)
                if pair is not None:
                    pairs.append(pair)
        given = (
            intrinsic
            if self.given_focal_length is None
            else Lens.PINHOLE.intrinsic(self.given_focal_length)
        )
        return SyntheticScene(
            images=MatchedImages(
                intrinsics=[given], images=features, matches=ViewGraph(count, pairs)
            ),
            rotations=rotations,
            translations=translations,
            points=points,
            image_components=np.zeros(count, dtype=np.int64),
            keypoint_points=owners,
        )

    @staticmethod
    def _rotations(centers: Float64Array, targets: Float64Array) -> Float64Array:
        # World-to-camera rotations looking from the centers at the targets.
        forward = targets - centers
        forward /= np.linalg.norm(forward, axis=1, keepdims=True)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        down = np.cross(forward, right)
        return np.stack([right, down, forward], axis=1)

    def _keypoints(
        self,
        rotations: Float64Array,
        translations: Float64Array,
        points: Float64Array,
        is_seen: BoolArray,
        generator: np.random.Generator,
    ) -> tuple[list[ImageFeatures], list[IntegerArray]]:
        intrinsic = Lens.PINHOLE.intrinsic()
        size = np.asarray(intrinsic.image_size, dtype=np.float64)
        features: list[ImageFeatures] = []
        owners: list[IntegerArray] = []
        for image in range(self.image_count):
            rotation = cast(Float64Array, rotations[image])
            camera_points = points @ rotation.T + translations[[image]]
            projected = intrinsic.project(camera_points)
            pixels = np.asarray(projected.pixels, dtype=np.float64)
            visible = np.flatnonzero(
                np.asarray(projected.is_valid, dtype=np.bool_)
                & np.greater(camera_points[:, 2], 0.1)
                & np.all(np.greater_equal(pixels, 0.0), axis=1)
                & np.all(np.less(pixels, size - 1.0), axis=1)
                & cast(BoolArray, is_seen[image])
            )
            noisy = pixels[visible] + generator.normal(0.0, 0.5, (len(visible), 2))
            distractor_count = int(0.1 * len(visible))
            keypoints = np.concatenate(
                [noisy, generator.uniform(0.0, size - 1.0, (distractor_count, 2))]
            )
            owner = np.concatenate([visible, np.full(distractor_count, -1)])
            order = generator.permutation(len(keypoints))
            features.append(
                ImageFeatures(intrinsic_index=0, keypoints=keypoints[order])
            )
            owners.append(owner[order].astype(np.int64))
        return (features, owners)

    def _neighbor_pairs(self) -> list[tuple[int, int]]:
        count = self.image_count
        pairs = {
            (min(image, (image + step) % count), max(image, (image + step) % count))
            for image in range(count)
            for step in range(1, self.neighbor_count + 1)
        }
        return sorted(pairs)

    @staticmethod
    def _pair(
        first: int,
        second: int,
        owners: list[IntegerArray],
        twins: IntegerArray | None,
        generator: np.random.Generator,
    ) -> ImagePair[None] | None:
        # The matches of the shared points, or of the first image's points and
        # the second's twins, with 20 percent wrong matches.
        first_owners, second_owners = owners[first], owners[second]
        first_keypoints = np.flatnonzero(first_owners >= 0)
        second_keypoints = np.flatnonzero(second_owners >= 0)
        second_points = second_owners[second_keypoints]
        if twins is not None:
            second_points = twins[second_points]
        shared, first_indices, second_indices = np.intersect1d(
            first_owners[first_keypoints], second_points, return_indices=True
        )
        if len(shared) < 20:
            return None
        matches = np.stack(
            [first_keypoints[first_indices], second_keypoints[second_indices]], axis=1
        )
        wrong_count = int(round(0.25 * len(matches)))
        wrong = np.stack(
            [
                generator.integers(0, len(first_owners), wrong_count),
                generator.integers(0, len(second_owners), wrong_count),
            ],
            axis=1,
        )
        all_matches = np.concatenate([matches, wrong])
        scores = np.concatenate(
            [
                generator.uniform(0.3, 1.0, len(matches)),
                generator.uniform(0.0, 0.7, wrong_count),
            ]
        )
        order = generator.permutation(len(all_matches))
        return ImagePair(first, second, all_matches[order], None, scores[order])
