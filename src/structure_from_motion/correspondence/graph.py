from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from array_type import BoolArray
from camera_parameter import CameraModel, SingleIntrinsic
from view_graph import TrackBuilder, Tracks, ViewGraph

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
    track_builder : TrackBuilder
        How the matches were joined into tracks, which :meth:`restricted`
        repeats on fewer pairs.
    is_focal_length_known : BoolArray
        Whether the focal length of each intrinsic is known, (K,).
    """

    intrinsics: Sequence[SingleIntrinsic[CameraModel]]
    keypoints: KeypointTable
    view_graph: ViewGraph[TwoViewGeometry]
    tracks: Tracks
    observations: ObservationTable
    track_builder: TrackBuilder
    is_focal_length_known: BoolArray

    @property
    def image_count(self) -> int:
        """Return the number of images N."""
        return self.keypoints.image_count

    def restricted(self, is_pair_kept: BoolArray) -> CorrespondenceGraph:
        """
        Return the graph of the kept pairs, with its tracks joined anew from their matches.

        GLOMAP's ``TrackEngine`` builds its tracks from the pairs that survive
        rotation averaging in the same way: a wrong pair that is dropped then
        no longer fuses two tracks, which keeping the tracks of all pairs and
        removing observations would not undo.

        Parameters
        ----------
        is_pair_kept : BoolArray
            Whether each pair of the view graph is kept, (P,).

        Raises
        ------
        ValueError
            If the mask is not boolean with one entry per pair.
        """
        return self.rebuilt(self.view_graph.filtered(is_pair_kept), self.intrinsics)

    def rebuilt(
        self,
        view_graph: ViewGraph[TwoViewGeometry],
        intrinsics: Sequence[SingleIntrinsic[CameraModel]],
    ) -> CorrespondenceGraph:
        """
        Return a graph of other pairs and intrinsics, with its tracks joined anew.

        Parameters
        ----------
        view_graph : ViewGraph[TwoViewGeometry]
            Verified pairs of the same images and keypoints.
        intrinsics : Sequence[SingleIntrinsic[CameraModel]]
            Intrinsics of the K cameras, such as recalibrated ones.
        """
        tracks = self.track_builder.build(view_graph)
        return CorrespondenceGraph(
            intrinsics=tuple(intrinsics),
            keypoints=self.keypoints,
            view_graph=view_graph,
            tracks=tracks,
            observations=ObservationTable.from_tracks(tracks, self.keypoints),
            track_builder=self.track_builder,
            is_focal_length_known=self.is_focal_length_known,
        )
