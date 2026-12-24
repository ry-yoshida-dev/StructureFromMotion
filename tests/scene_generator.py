from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from array_type import Float64Array, IntegerArray
from camera_parameter import CameraModel, SingleIntrinsic
from view_graph import ImagePair, ViewGraph

from structure_from_motion import ImageFeatures, MatchedImages

from .camera_layout import CameraLayout
from .lens import Lens
from .match_scoring import MatchScoring
from .outlier_structure import OutlierStructure
from .point_layout import PointLayout
from .synthetic_scene import SyntheticScene

_COMPONENT_SPACING = 1000.0
# Distance between the cameras of a strip, at a height of 10: neighbors see the
# ground at about 17 degrees.
_STRIP_SPACING = 4.0


@dataclass(frozen=True)
class SceneGenerator:
    """
    Generate matched images of a synthetic scene with known geometry.

    Parameters
    ----------
    image_count : int
        Number of images N, split evenly between the components.
    point_count : int
        Number of points of each component.
    camera_layout : CameraLayout
        Placement of the cameras.
    point_layout : PointLayout
        Placement of the points.
    lens : Lens
        Camera model shared by all images.
    noise_pixels : float
        Standard deviation of the keypoint noise in pixels.
    outlier_ratio : float
        Fraction of the putative matches of a pair that are wrong.
    outlier_structure : OutlierStructure
        How the wrong matches are made.
    match_scoring : MatchScoring
        What the scores of the matches tell.
    component_count : int
        Number of components that share no matches.
    neighbor_count : int
        Images on each side of an image that it is matched with.
    distractor_ratio : float
        Keypoints without a point, as a fraction of the visible points.
    seed : int
        Seed of the generator.
    """

    image_count: int = 24
    point_count: int = 600
    camera_layout: CameraLayout = CameraLayout.ORBIT
    point_layout: PointLayout = PointLayout.VOLUME
    lens: Lens = Lens.PINHOLE
    noise_pixels: float = 0.5
    outlier_ratio: float = 0.2
    outlier_structure: OutlierStructure = OutlierStructure.UNIFORM
    match_scoring: MatchScoring = MatchScoring.INFORMATIVE
    component_count: int = 1
    neighbor_count: int = 4
    distractor_ratio: float = 0.1
    seed: int = 0

    def generate(self) -> SyntheticScene:
        """Return the scene."""
        generator = np.random.default_rng(self.seed)
        intrinsic = self.lens.intrinsic()
        per_component = self.image_count // self.component_count
        rotation_blocks: list[Float64Array] = []
        center_blocks: list[Float64Array] = []
        point_blocks: list[Float64Array] = []
        for component in range(self.component_count):
            offset = np.array([component * _COMPONENT_SPACING, 0.0, 0.0])
            rotations, centers = self._cameras(per_component, generator)
            rotation_blocks.append(rotations)
            center_blocks.append(centers + offset)
            point_blocks.append(self._points(generator) + offset)
        all_rotations = np.concatenate(rotation_blocks)
        all_centers = np.concatenate(center_blocks)
        all_translations = cast(
            Float64Array, -np.einsum("nij,nj->ni", all_rotations, all_centers)
        )
        points = np.concatenate(point_blocks)
        point_components = np.repeat(np.arange(self.component_count), self.point_count)
        image_components = np.repeat(np.arange(self.component_count), per_component)
        features, keypoint_points = self._keypoints(
            intrinsic,
            all_rotations,
            all_translations,
            points,
            point_components,
            image_components,
            generator,
        )
        pairs = self._matches(keypoint_points, generator)
        images = MatchedImages(
            intrinsics=[intrinsic],
            images=features,
            matches=ViewGraph(len(features), pairs),
        )
        return SyntheticScene(
            images=images,
            rotations=all_rotations,
            translations=all_translations,
            points=points,
            image_components=image_components,
            keypoint_points=keypoint_points,
        )

    def _cameras(
        self, count: int, generator: np.random.Generator
    ) -> tuple[Float64Array, Float64Array]:
        # World-to-camera rotations (C, 3, 3) and centers (C, 3).
        steps = np.arange(count, dtype=np.float64)
        match self.camera_layout:
            case CameraLayout.ORBIT:
                angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
                heights = 1.5 + 0.5 * np.sin(3.0 * angles)
                centers = np.stack(
                    [7.0 * np.cos(angles), 7.0 * np.sin(angles), heights], axis=1
                )
                targets = generator.normal(0.0, 0.2, (count, 3))
                up = np.array([0.0, 0.0, 1.0])
            case CameraLayout.FORWARD_MOTION:
                centers = np.stack(
                    [0.3 * np.sin(0.3 * steps), np.zeros(count), steps], axis=1
                )
                targets = (
                    centers
                    + np.array([0.0, 0.0, 10.0])
                    + generator.normal(0.0, 0.5, (count, 3))
                )
                up = np.array([0.0, -1.0, 0.0])
            case CameraLayout.STRIP:
                centers = np.stack(
                    [_STRIP_SPACING * steps, np.zeros(count), np.full(count, 10.0)],
                    axis=1,
                )
                targets = (
                    centers
                    + np.array([10.0, 0.0, -10.0])
                    + generator.normal(0.0, 0.5, (count, 3))
                )
                up = np.array([0.0, 0.0, 1.0])
        forward = targets - centers
        forward /= np.linalg.norm(forward, axis=1, keepdims=True)
        right = np.cross(forward, up)
        right /= np.linalg.norm(right, axis=1, keepdims=True)
        down = np.cross(forward, right)
        return (np.stack([right, down, forward], axis=1), centers)

    def _points(self, generator: np.random.Generator) -> Float64Array:
        count = self.point_count
        is_plane = self.point_layout is PointLayout.PLANE
        match self.camera_layout:
            case CameraLayout.ORBIT:
                if is_plane:
                    points = generator.uniform(-3.5, 3.5, (count, 3))
                    points[:, 2] = 0.0
                    return points
                return generator.uniform(-2.5, 2.5, (count, 3))
            case CameraLayout.STRIP:
                end = _STRIP_SPACING * (self.image_count // self.component_count)
                points = generator.uniform(
                    [-8.0, -6.0, 0.0], [end + 30.0, 6.0, 3.0], (count, 3)
                )
                if is_plane:
                    points[:, 2] = 0.0
                return points
            case CameraLayout.FORWARD_MOTION:
                length = float(self.image_count // self.component_count) + 15.0
                if is_plane:
                    points = generator.uniform(
                        [-8.0, 0.0, 2.0], [8.0, 0.0, length], (count, 3)
                    )
                    points[:, 1] = 1.5
                    return points
                # The walls of a street: points beside the path, none ahead on it.
                points = generator.uniform(
                    [2.0, -3.0, 2.0], [6.0, 3.0, length], (count, 3)
                )
                points[:, 0] *= generator.choice([-1.0, 1.0], count)
                return points

    def _keypoints(
        self,
        intrinsic: SingleIntrinsic[CameraModel],
        rotations: Float64Array,
        translations: Float64Array,
        points: Float64Array,
        point_components: IntegerArray,
        image_components: IntegerArray,
        generator: np.random.Generator,
    ) -> tuple[list[ImageFeatures], list[IntegerArray]]:
        features: list[ImageFeatures] = []
        keypoint_points: list[IntegerArray] = []
        size = np.asarray(intrinsic.image_size, dtype=np.float64)
        components = cast(list[int], image_components.tolist())
        for image, component in enumerate(components):
            members = np.flatnonzero(np.equal(point_components, component))
            rotation = cast(Float64Array, rotations[image])
            camera_points = points[members] @ rotation.T + translations[[image]]
            projected = intrinsic.project(camera_points)
            pixels = np.asarray(projected.pixels, dtype=np.float64)
            is_visible = (
                np.asarray(projected.is_valid, dtype=np.bool_)
                & np.greater(camera_points[:, 2], 0.1)
                & np.all(np.greater_equal(pixels, 0.0), axis=1)
                & np.all(np.less(pixels, size - 1.0), axis=1)
            )
            visible = members[is_visible]
            noisy = pixels[is_visible] + generator.normal(
                0.0, self.noise_pixels, (len(visible), 2)
            )
            distractor_count = int(self.distractor_ratio * len(visible))
            distractors = generator.uniform(0.0, size - 1.0, (distractor_count, 2))
            keypoints = np.concatenate([noisy, distractors])
            owners = np.concatenate([visible, np.full(distractor_count, -1)])
            order = generator.permutation(len(keypoints))
            features.append(
                ImageFeatures(intrinsic_index=0, keypoints=keypoints[order])
            )
            keypoint_points.append(owners[order].astype(np.int64))
        return (features, keypoint_points)

    def _matches(
        self,
        keypoint_points: list[IntegerArray],
        generator: np.random.Generator,
    ) -> list[ImagePair[None]]:
        pairs: list[ImagePair[None]] = []
        per_component = self.image_count // self.component_count
        image_pairs: set[tuple[int, int]] = set()
        for component in range(self.component_count):
            base = component * per_component
            for local in range(per_component):
                for step in range(1, self.neighbor_count + 1):
                    other = local + step
                    if self.camera_layout is CameraLayout.ORBIT:
                        other %= per_component
                    if other >= per_component or other == local:
                        continue
                    image_pairs.add(
                        (base + min(local, other), base + max(local, other))
                    )
        for first, second in sorted(image_pairs):
            first_owners = keypoint_points[first]
            second_owners = keypoint_points[second]
            shared, first_keypoints, second_keypoints = np.intersect1d(
                first_owners[first_owners >= 0],
                second_owners[second_owners >= 0],
                return_indices=True,
            )
            if len(shared) < 20:
                continue
            first_positions = np.flatnonzero(first_owners >= 0)[first_keypoints]
            second_positions = np.flatnonzero(second_owners >= 0)[second_keypoints]
            matches = np.stack([first_positions, second_positions], axis=1)
            outlier_count = int(
                round(self.outlier_ratio / (1.0 - self.outlier_ratio) * len(matches))
            )
            wrong = self._wrong_matches(
                first_owners, second_owners, outlier_count, generator
            )
            all_matches = np.concatenate([matches, wrong])
            scores = self._scores(len(matches), len(wrong), generator)
            order = generator.permutation(len(all_matches))
            pairs.append(
                ImagePair(
                    first,
                    second,
                    all_matches[order],
                    None,
                    None if scores is None else scores[order],
                )
            )
        return pairs

    def _wrong_matches(
        self,
        first_owners: IntegerArray,
        second_owners: IntegerArray,
        count: int,
        generator: np.random.Generator,
    ) -> IntegerArray:
        # Wrong matches with shape (W, 2), W at most ``count``.
        match self.outlier_structure:
            case OutlierStructure.UNIFORM:
                return np.stack(
                    [
                        generator.integers(0, len(first_owners), count),
                        generator.integers(0, len(second_owners), count),
                    ],
                    axis=1,
                )
            case OutlierStructure.REPETITIVE:
                # The twin of point p is p ^ 1, the same for every pair.
                twins = np.where(first_owners >= 0, first_owners ^ 1, -2)
                second_positions = np.full(
                    int(np.max(second_owners, initial=0)) + 2, -1, dtype=np.int64
                )
                is_owned = second_owners >= 0
                second_positions[second_owners[is_owned]] = np.flatnonzero(is_owned)
                is_paired = (twins >= 0) & (twins < len(second_positions))
                firsts = np.flatnonzero(is_paired)
                seconds = second_positions[twins[firsts]]
                firsts, seconds = firsts[seconds >= 0], seconds[seconds >= 0]
                chosen = generator.permutation(len(firsts))[:count]
                return np.stack([firsts[chosen], seconds[chosen]], axis=1)

    def _scores(
        self, correct_count: int, wrong_count: int, generator: np.random.Generator
    ) -> Float64Array | None:
        # Scores of the correct matches followed by the wrong ones.
        match self.match_scoring:
            case MatchScoring.INFORMATIVE:
                return np.concatenate(
                    [
                        generator.uniform(0.3, 1.0, correct_count),
                        generator.uniform(0.0, 0.7, wrong_count),
                    ]
                )
            case MatchScoring.UNINFORMATIVE:
                return generator.uniform(0.0, 1.0, correct_count + wrong_count)
            case MatchScoring.ABSENT:
                return None
