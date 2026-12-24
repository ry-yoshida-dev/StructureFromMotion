from __future__ import annotations

from enum import Enum


class MappingStage(Enum):
    """
    A stage of the pipeline whose running time is measured.

    Attributes
    ----------
    TWO_VIEW_ESTIMATION : MappingStage
        Unprojection of keypoints and verification of image pairs.
    CORRESPONDENCE_GRAPH : MappingStage
        Filtering of pairs and building of tracks.
    INITIALIZATION : MappingStage
        Initial pair selection, triangulation, and two-view adjustment.
    NEXT_VIEW_SELECTION : MappingStage
        Ranking of the images to register next.
    REGISTRATION : MappingStage
        Absolute poses of new images.
    TRIANGULATION : MappingStage
        Continuation and creation of points, and re-triangulation.
    LOCAL_ADJUSTMENT : MappingStage
        Bundle adjustment around newly registered images.
    GLOBAL_ADJUSTMENT : MappingStage
        Bundle adjustment of whole models.
    FILTERING : MappingStage
        Removal of observations and points that fail their checks.
    """

    TWO_VIEW_ESTIMATION = "two_view_estimation"
    CORRESPONDENCE_GRAPH = "correspondence_graph"
    INITIALIZATION = "initialization"
    NEXT_VIEW_SELECTION = "next_view_selection"
    REGISTRATION = "registration"
    TRIANGULATION = "triangulation"
    LOCAL_ADJUSTMENT = "local_adjustment"
    GLOBAL_ADJUSTMENT = "global_adjustment"
    FILTERING = "filtering"
