from __future__ import annotations

from dataclasses import dataclass
from typing import cast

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
    row_observations : IntegerArray
        Observation of each keypoint row, -1 for keypoints in no track, (R,).
    """

    image_indices: IntegerArray
    keypoint_indices: IntegerArray
    track_indices: IntegerArray
    keypoint_rows: IntegerArray
    track_offsets: IntegerArray
    image_order: IndexArray
    image_offsets: IntegerArray
    row_observations: IntegerArray

    @classmethod
    def from_tracks(cls, tracks: Tracks, keypoints: KeypointTable) -> ObservationTable:
        """Index the observations of ``tracks``, whose keypoints are in ``keypoints``."""
        images = np.asarray(tracks.image_indices, dtype=np.int64)
        track_offsets = np.zeros(tracks.track_count + 1, dtype=np.int64)
        track_offsets[1:] = np.cumsum(tracks.lengths)
        image_counts = np.bincount(images, minlength=keypoints.image_count)
        image_offsets = np.zeros(keypoints.image_count + 1, dtype=np.int64)
        image_offsets[1:] = np.cumsum(image_counts)
        keypoint_indices = np.asarray(tracks.keypoint_indices, dtype=np.int64)
        keypoint_rows = keypoints.rows(images, keypoint_indices)
        row_observations = np.full(len(keypoints.pixels), -1, dtype=np.int64)
        row_observations[keypoint_rows] = np.arange(len(keypoint_rows))
        return cls(
            image_indices=images,
            keypoint_indices=keypoint_indices,
            track_indices=np.asarray(tracks.track_indices, dtype=np.int64),
            keypoint_rows=keypoint_rows,
            track_offsets=track_offsets,
            image_order=np.argsort(images, kind="stable"),
            image_offsets=image_offsets,
            row_observations=row_observations,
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

    def of_tracks(self, tracks: IntegerArray) -> IndexArray:
        """
        Return the observations of ``tracks``, track by track.

        Parameters
        ----------
        tracks : IntegerArray
            Distinct tracks with shape (K,).

        Returns
        -------
        IndexArray
            The concatenated slices of the tracks, in the order of ``tracks``.
        """
        starts = self.track_offsets[tracks]
        lengths = self.track_offsets[tracks + 1] - starts
        total = int(np.sum(lengths))
        if total == 0:
            return np.empty(0, dtype=np.intp)
        # Each slice continues from its start: offset the running count by the
        # start of the slice minus the observations of the slices before it.
        shifts = starts - (np.cumsum(lengths) - lengths)
        return cast(IndexArray, np.arange(total) + np.repeat(shifts, lengths))

    def of_images(self, images: IntegerArray) -> IndexArray:
        """Return the observations of ``images``, image by image."""
        starts = self.image_offsets[images]
        lengths = self.image_offsets[images + 1] - starts
        total = int(np.sum(lengths))
        if total == 0:
            return np.empty(0, dtype=np.intp)
        shifts = starts - (np.cumsum(lengths) - lengths)
        observations: IndexArray = self.image_order[
            np.arange(total) + np.repeat(shifts, lengths)
        ]
        return observations
