from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, IntegerArray
from multi_view_geometry import GraphEdges

from .component_ranker import ComponentRanker
from .positioned_tracks import PositionedTracks


@dataclass(frozen=True)
class ScaleConsistentComponentSplitter:
    """
    Split the rigid components of global positioning where only points at inconsistent depths hold them together.

    Positioning fixes each rigid component up to one scale, but with a robust
    loss a group of cameras that wrong relative rotations tie to the others
    can settle at a scale of its own: in ETH3D's meadow, the 13 cameras whose
    rotations agreed shrank to a thousandth of their size, while the two whose
    rotations were 6 degrees off stayed at full size, held by points that the
    rays of both groups reach only far beyond the depths of the others. The
    component is rigid and every ray agrees with its point, so neither the
    rigidity analysis nor the angle of the rays tells it apart. The depths do:
    an observation is consistent when the logarithm of its depth lies within
    ``log(max_depth_ratio)`` of the median over its image's agreeing
    observations, two images are linked when at least
    ``minimum_shared_point_count`` points have consistent observations in
    both, and each rigid component splits into the connected components of
    these links. GLOMAP has no such step, though its optional pruning of
    weakly connected images, also off by default, links images by the points
    they share in the same manner.

    Parameters
    ----------
    max_depth_ratio : float, default 100.0
        Largest ratio between an observation's depth and the median depth of
        its image's agreeing observations, either way, for the observation to
        link its image; infinity links by every agreeing observation. In
        meadow the depths of the two groups differ by a factor of 10^4, while
        a factor of 10 already cuts off an image that sees only 11 points.
    minimum_shared_point_count : int, default 5
        Fewest points with consistent observations in two images for them to
        be linked, the fewest points GLOMAP's pruning counts for a pair.

    Raises
    ------
    ValueError
        If the depth ratio is below 1 or NaN, or the point count not positive.
    """

    max_depth_ratio: float = 100.0
    minimum_shared_point_count: int = 5

    def __post_init__(self) -> None:
        """Validate the ratio and the count."""
        if not self.max_depth_ratio >= 1.0:
            raise ValueError(
                f"Invalid max depth ratio: must be at least 1, got {self.max_depth_ratio}."
            )
        if self.minimum_shared_point_count < 1:
            raise ValueError(
                f"Invalid minimum shared point count: must be positive, got {self.minimum_shared_point_count}."
            )

    def component_images(
        self,
        positioned: PositionedTracks,
        observation_images: IntegerArray,
        is_agreeing: BoolArray,
        minimum_size: int,
    ) -> list[IntegerArray]:
        """
        Return the images of each split component of at least ``minimum_size``, largest first.

        Parameters
        ----------
        positioned : PositionedTracks
            The result of global positioning.
        observation_images : IntegerArray
            Image of each observation of the positioning, (M,).
        is_agreeing : BoolArray
            Whether each observation of the positioning agrees with its point,
            (M,).
        minimum_size : int
            Fewest images of a returned component.
        """
        positions = positioned.positions
        image_count = len(positions.centers)
        rigid = np.full(image_count, -1, dtype=np.int64)
        for label, images in enumerate(positioned.component_images(1)):
            rigid[images] = label
        links = self.links(positioned, observation_images, is_agreeing)
        linked = GraphEdges(links, image_count).component_indices
        # An image without links is a component of its own; images are split by
        # their rigid component and their linked one together, and those in no
        # rigid component stay out.
        linked = np.where(linked >= 0, linked, image_count + np.arange(image_count))
        _, labels = np.unique(rigid * 2 * image_count + linked, return_inverse=True)
        labels = np.where(rigid >= 0, labels.astype(np.int64), -1)
        labels = ComponentRanker.ranked(labels)
        sizes = np.bincount(labels[labels >= 0], minlength=1)
        return [
            np.flatnonzero(np.equal(labels, label))
            for label in range(len(sizes))
            if sizes[label] >= minimum_size
        ]

    def links(
        self,
        positioned: PositionedTracks,
        observation_images: IntegerArray,
        is_agreeing: BoolArray,
    ) -> IntegerArray:
        """
        Return the pairs of linked images, (L, 2), the first below the second.

        Parameters
        ----------
        positioned : PositionedTracks
            The result of global positioning.
        observation_images : IntegerArray
            Image of each observation of the positioning, (M,).
        is_agreeing : BoolArray
            Whether each observation of the positioning agrees with its point,
            (M,).
        """
        is_consistent = self.consistent(positioned, observation_images, is_agreeing)
        points = positioned.observation_points[is_consistent]
        images = observation_images[is_consistent].astype(np.int64)
        order = np.lexsort((images, points))
        points, images = points[order], images[order]
        # A track kept with two keypoints in one image counts once for the image.
        is_distinct = np.ones(len(points), dtype=np.bool_)
        is_distinct[1:] = np.not_equal(points[1:], points[:-1]) | np.not_equal(
            images[1:], images[:-1]
        )
        points, images = points[is_distinct], images[is_distinct]
        image_count = len(positioned.positions.centers)
        # Every pair of images of a point, as the images that lie ``offset``
        # places apart in its run, for every offset below the longest run.
        keys: list[IntegerArray] = []
        for offset in range(1, len(points)):
            is_same = np.equal(points[offset:], points[:-offset])
            if not np.any(is_same):
                break
            keys.append(
                images[:-offset][is_same] * image_count + images[offset:][is_same]
            )
        if not keys:
            return np.empty((0, 2), dtype=np.int64)
        pair_keys, counts = np.unique(np.concatenate(keys), return_counts=True)
        kept = pair_keys[counts >= self.minimum_shared_point_count]
        return np.stack((kept // image_count, kept % image_count), axis=1)

    def consistent(
        self,
        positioned: PositionedTracks,
        observation_images: IntegerArray,
        is_agreeing: BoolArray,
    ) -> BoolArray:
        """
        Return whether each observation is agreeing and at a depth consistent with its image's, (M,).

        Parameters
        ----------
        positioned : PositionedTracks
            The result of global positioning.
        observation_images : IntegerArray
            Image of each observation of the positioning, (M,).
        is_agreeing : BoolArray
            Whether each observation of the positioning agrees with its point,
            (M,).
        """
        positions = positioned.positions
        offsets = (
            positions.points[positioned.observation_points]
            - positions.centers[observation_images]
        )
        depths = np.linalg.norm(offsets, axis=1)
        used = np.flatnonzero(is_agreeing & (depths > 0.0))
        log_depths = np.log(depths[used])
        images = observation_images[used]
        # The median log depth of each image from its sorted run.
        order = np.lexsort((log_depths, images))
        sorted_depths = log_depths[order]
        image_count = len(positions.centers)
        counts = np.bincount(images, minlength=image_count)
        starts = np.cumsum(counts) - counts
        lower = starts + np.maximum(counts - 1, 0) // 2
        upper = starts + counts // 2
        is_seen = counts > 0
        medians = np.full(image_count, np.nan)
        medians[is_seen] = 0.5 * (
            sorted_depths[lower[is_seen]] + sorted_depths[upper[is_seen]]
        )
        is_consistent = np.zeros(len(is_agreeing), dtype=np.bool_)
        is_consistent[used] = np.abs(log_depths - medians[images]) <= math.log(
            self.max_depth_ratio
        )
        return is_consistent
