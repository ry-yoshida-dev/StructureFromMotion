from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .correspondence import CorrespondenceGraph, CorrespondenceGraphBuilder
from .features import KeypointTable, MatchedImages
from .pipeline_parameters import StructureFromMotionParameters
from .result import MappingResult
from .timing import MappingStage, StageTimer
from .two_view import TwoViewEstimator


@dataclass(frozen=True)
class StructureFromMotionPipeline:
    """
    Structure from motion from keypoints and matches to reconstructed models.

    The keypoints are unprojected to rays of their camera models, the matches of
    every pair verified by a relative pose, the verified matches joined into
    tracks, and the mapper reconstructs the models.

    Parameters
    ----------
    parameters : StructureFromMotionParameters, optional
        Settings of every stage.
    """

    parameters: StructureFromMotionParameters = field(
        default_factory=StructureFromMotionParameters
    )

    def reconstruct(
        self, images: MatchedImages, timer: StageTimer | None = None
    ) -> MappingResult:
        """
        Reconstruct the models of ``images``.

        Parameters
        ----------
        images : MatchedImages
            Intrinsics, keypoints, and putative matches.
        timer : StageTimer | None, optional
            Timer of the stages, a new one by default; a subclass that overrides
            ``measure`` sees every stage as it starts, for example to show
            progress.
        """
        timer = StageTimer() if timer is None else timer
        graph = self.correspondences(images, timer)
        parameters = self.parameters
        mapper = parameters.mapper.build_mapper(parameters.seed)
        mapped = mapper.reconstruct(graph, timer)
        image_models = np.full(images.image_count, -1, dtype=np.int64)
        for index, model in enumerate(mapped.models):
            image_models[model.image_indices] = index
        return MappingResult(
            models=mapped.models,
            image_models=image_models,
            correspondence_graph=mapped.correspondence_graph,
            timings=timer.timings(),
        )

    def correspondences(
        self, images: MatchedImages, timer: StageTimer
    ) -> CorrespondenceGraph:
        """
        Verify the pairs of ``images`` and join their matches into tracks.

        Parameters
        ----------
        images : MatchedImages
            Intrinsics, keypoints, and putative matches.
        timer : StageTimer
            Accumulates the time of each stage.
        """
        parameters = self.parameters
        with timer.measure(MappingStage.TWO_VIEW_ESTIMATION):
            keypoints = KeypointTable.from_images(
                images, parameters.keypoint_standard_deviation
            )
            counts = np.diff(keypoints.offsets)
            rows = np.arange(len(keypoints.pixels))
            rays, is_valid = keypoints.rays(
                images.intrinsics, rows, np.repeat(np.arange(len(counts)), counts)
            )
            verified = TwoViewEstimator(parameters.two_view, parameters.seed).estimate(
                images, keypoints, rays, is_valid
            )
        with timer.measure(MappingStage.CORRESPONDENCE_GRAPH):
            return CorrespondenceGraphBuilder(parameters.correspondence).build(
                images, keypoints, verified
            )
