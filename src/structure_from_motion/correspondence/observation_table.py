from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import IndexArray, IntegerArray
from view_graph import Tracks

from ..features import KeypointTable


@dataclass(frozen=True, eq=False)
class ObservationTable:
    """
    The observations of all tracks as flat arrays, indexed by track and by image.

    Observation ``o`` is keypoint ``keypoint_indices[o]`` of image
    ``image_indices[o]``, seeing track ``track_indices[o]``. Observations are
    sorted by track, so the observations of track ``t`` are the slice
    ``track_offsets[t]:track_offsets[t + 1]``, and ``image_order`` lists them by
    image.

    Attributes
    ----------
    image_indices, keypoint_indices, track_indices : IntegerArray
        Image, keypoint, and track of each observation, with shape (O,).
    keypoint_rows : IntegerArray
        Row of each observation's keypoint in the keypoint table, (O,).
    track_offsets : IntegerArray
        First observation of each track, with shape (T + 1,).
    image_order : IndexArray
        Observations sorted by image, (O,).
    image_offsets : IntegerArray
        First position in ``image_order`` of each image, with shape (N + 1,).
    """

    image_indices: IntegerArray
    keypoint_indices: IntegerArray
    track_indices: IntegerArray
    keypoint_rows: IntegerArray
    track_offsets: IntegerArray
    image_order: IndexArray
    image_offsets: IntegerArray

    @classmethod
    def of(cls, tracks: Tracks, keypoints: KeypointTable) -> ObservationTable:
        """Index the observations of ``tracks``, whose keypoints are in ``keypoints``."""
        images = np.asarray(tracks.image_indices, dtype=np.int64)
        track_offsets = np.zeros(tracks.track_count + 1, dtype=np.int64)
        track_offsets[1:] = np.cumsum(tracks.lengths)
        image_counts = np.bincount(images, minlength=keypoints.image_count)
        image_offsets = np.zeros(keypoints.image_count + 1, dtype=np.int64)
        image_offsets[1:] = np.cumsum(image_counts)
        keypoint_indices = np.asarray(tracks.keypoint_indices, dtype=np.int64)
        return cls(
            image_indices=images,
            keypoint_indices=keypoint_indices,
            track_indices=np.asarray(tracks.track_indices, dtype=np.int64),
            keypoint_rows=keypoints.rows(images, keypoint_indices),
            track_offsets=track_offsets,
            image_order=np.argsort(images, kind="stable"),
            image_offsets=image_offsets,
        )

    @property
    def count(self) -> int:
        """Return the number of observations O."""
        return len(self.image_indices)

    @property
    def track_count(self) -> int:
        """Return the number of tracks T."""
        return len(self.track_offsets) - 1

    @property
    def track_lengths(self) -> IntegerArray:
        """Return the number of observations of each track, with shape (T,)."""
        return np.diff(self.track_offsets)

    def of_image(self, image: int) -> IndexArray:
        """Return the observations of ``image``, ascending by track."""
        return self.image_order[
            self.image_offsets[image] : self.image_offsets[image + 1]
        ]
