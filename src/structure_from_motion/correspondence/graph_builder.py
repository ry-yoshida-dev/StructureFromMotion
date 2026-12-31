from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from view_graph import ViewGraph

from ..features import KeypointTable, MatchedImages
from ..two_view import TwoViewGeometry
from .graph import CorrespondenceGraph
from .observation_table import ObservationTable
from .parameters import CorrespondenceParameters


@dataclass(frozen=True)
class CorrespondenceGraphBuilder:
    """
    Keep the usable verified pairs and join their matches into tracks.

    Parameters
    ----------
    parameters : CorrespondenceParameters, optional
        Which pairs are kept and how tracks are built.
    """

    parameters: CorrespondenceParameters = field(
        default_factory=CorrespondenceParameters
    )

    def build(
        self,
        images: MatchedImages,
        keypoints: KeypointTable,
        verified: ViewGraph[TwoViewGeometry],
    ) -> CorrespondenceGraph:
        """
        Build the correspondence graph of verified pairs.

        Parameters
        ----------
        images : MatchedImages
            The images and their intrinsics.
        keypoints : KeypointTable
            The keypoints of ``images``.
        verified : ViewGraph[TwoViewGeometry]
            Pairs with their two-view geometries and inlier matches.
        """
        parameters = self.parameters
        is_kept = np.array(
            [
                pair.geometry.configuration.is_verified
                and (
                    parameters.is_panoramic_pair_used
                    or pair.geometry.configuration.is_translation_determined
                )
                for pair in verified.pairs
            ],
            dtype=np.bool_,
        )
        graph = verified.filtered(is_kept)
        tracks = parameters.track_builder.build(graph)
        return CorrespondenceGraph(
            intrinsics=tuple(images.intrinsics),
            keypoints=keypoints,
            view_graph=graph,
            tracks=tracks,
            observations=ObservationTable.from_tracks(tracks, keypoints),
            track_builder=parameters.track_builder,
            is_focal_length_known=np.array(
                images.is_focal_length_known, dtype=np.bool_
            ),
        )
