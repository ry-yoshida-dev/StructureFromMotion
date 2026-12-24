from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from camera_parameter import CameraModel, SingleIntrinsic
from view_graph import Tracks, ViewGraph

from ..features import KeypointTable
from ..two_view import TwoViewGeometry
from .observation_table import ObservationTable


@dataclass(frozen=True, eq=False)
class CorrespondenceGraph:
    """
    Verified image pairs and the feature tracks joined from their matches.

    It is everything a mapper needs: the cameras, the keypoints, the pairs with
    their two-view geometries, and the tracks with their observations.

    Attributes
    ----------
    intrinsics : Sequence[SingleIntrinsic[CameraModel]]
        Initial intrinsics of the K cameras.
    keypoints : KeypointTable
        Keypoints of all images.
    view_graph : ViewGraph[TwoViewGeometry]
        Verified pairs with their inlier matches.
    tracks : Tracks
        Tracks joined from the inlier matches.
    observations : ObservationTable
        Observations of the tracks.
    """

    intrinsics: Sequence[SingleIntrinsic[CameraModel]]
    keypoints: KeypointTable
    view_graph: ViewGraph[TwoViewGeometry]
    tracks: Tracks
    observations: ObservationTable

    @property
    def image_count(self) -> int:
        """Return the number of images N."""
        return self.keypoints.image_count
