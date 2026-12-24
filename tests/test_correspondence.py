from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from multi_view_geometry import Pose
from rotation import RotationMatrix
from view_graph import ImagePair, ViewGraph

from structure_from_motion import (
    CorrespondenceGraph,
    CorrespondenceGraphBuilder,
    CorrespondenceParameters,
    KeypointTable,
    TwoViewConfiguration,
    TwoViewGeometry,
)

from .synthetic_scene import SyntheticScene


def test_observation_table_indexes_tracks_and_images(
    graph: CorrespondenceGraph,
) -> None:
    table = graph.observations
    tracks = graph.tracks
    assert table.count == tracks.observation_count
    assert table.track_count == tracks.track_count
    np.testing.assert_array_equal(table.track_lengths, tracks.lengths)
    offsets = cast(list[int], table.track_offsets.tolist())
    for track in (0, tracks.track_count - 1):
        start, stop = offsets[track], offsets[track + 1]
        assert np.all(np.equal(table.track_indices[start:stop], track))
    for image in range(graph.image_count):
        observations = table.of_image(image)
        assert np.all(np.equal(table.image_indices[observations], image))
    keypoint_offsets = cast(list[int], graph.keypoints.offsets.tolist())
    np.testing.assert_array_equal(
        graph.keypoints.pixels[table.keypoint_rows],
        np.concatenate(
            [
                graph.keypoints.pixels[[keypoint_offsets[image] + keypoint]]
                for image, keypoint in zip(
                    cast(list[int], table.image_indices.tolist()),
                    cast(list[int], table.keypoint_indices.tolist()),
                    strict=True,
                )
            ]
        ),
    )


def test_tracks_follow_true_points(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    table = graph.observations
    point_lists = [cast(list[int], points.tolist()) for points in scene.keypoint_points]
    owners = np.array(
        [
            point_lists[image][keypoint]
            for image, keypoint in zip(
                cast(list[int], table.image_indices.tolist()),
                cast(list[int], table.keypoint_indices.tolist()),
                strict=True,
            )
        ]
    )
    starts = table.track_offsets[:-1]
    is_consistent = np.equal(owners, np.repeat(owners[starts], table.track_lengths))
    assert np.mean(is_consistent) > 0.99


def _geometry(configuration: TwoViewConfiguration) -> TwoViewGeometry:
    pose = Pose(
        rotation=RotationMatrix(value=np.eye(3)), translation=np.array([1.0, 0.0, 0.0])
    )
    return TwoViewGeometry(configuration, (pose,), (0.1,), 0, 20, 0.0, 0.0)


@pytest.mark.parametrize(
    ("is_panoramic_pair_used", "expected"), [(True, 2), (False, 1)]
)
def test_builder_filters_pairs(
    is_panoramic_pair_used: bool, expected: int, scene: SyntheticScene
) -> None:
    matches = np.stack([np.arange(20), np.arange(20)], axis=1)
    verified = ViewGraph(
        4,
        [
            ImagePair(0, 1, matches, _geometry(TwoViewConfiguration.CALIBRATED)),
            ImagePair(1, 2, matches, _geometry(TwoViewConfiguration.PANORAMIC)),
            ImagePair(2, 3, matches, _geometry(TwoViewConfiguration.DEGENERATE)),
            ImagePair(0, 3, matches[:5], _geometry(TwoViewConfiguration.CALIBRATED)),
        ],
    )
    images = scene.images
    subset = type(images)(images.intrinsics, images.images[:4], ViewGraph(4, []))
    keypoints = KeypointTable.of(subset, 1.0)
    builder = CorrespondenceGraphBuilder(
        CorrespondenceParameters(is_panoramic_pair_used=is_panoramic_pair_used)
    )
    built = builder.build(subset, keypoints, verified)
    assert built.view_graph.pair_count == expected
    assert built.image_count == 4
    with pytest.raises(ValueError, match="minimum inlier count"):
        _ = CorrespondenceParameters(minimum_inlier_count=0)
