from __future__ import annotations

import numpy as np
import pytest
from view_graph import ImagePair, ViewGraph

from structure_from_motion import (
    AngularResolution,
    ImageFeatures,
    KeypointTable,
    MatchedImages,
)

from .lens import Lens


def _images(covariances: np.ndarray | None = None) -> MatchedImages:
    keypoints = np.array([[512.0, 384.0], [100.0, 50.0], [900.0, 700.0]])
    return MatchedImages(
        intrinsics=[Lens.PINHOLE.intrinsic(), Lens.FISHEYE.intrinsic()],
        images=[
            ImageFeatures(0, keypoints, covariances),
            ImageFeatures(1, keypoints[:2]),
        ],
        matches=ViewGraph(2, [ImagePair(0, 1, np.array([[0, 0], [1, 1]]), None)]),
    )


def test_image_features_validate() -> None:
    with pytest.raises(ValueError, match="intrinsic index"):
        _ = ImageFeatures(-1, np.zeros((1, 2)))
    with pytest.raises(ValueError, match="shape"):
        _ = ImageFeatures(0, np.zeros((1, 3)))
    with pytest.raises(ValueError, match="finite"):
        _ = ImageFeatures(0, np.array([[np.nan, 0.0]]))
    with pytest.raises(ValueError, match="positive definite"):
        _ = ImageFeatures(0, np.zeros((1, 2)), -np.eye(2)[np.newaxis])
    with pytest.raises(ValueError, match="symmetric"):
        _ = ImageFeatures(0, np.zeros((1, 2)), np.array([[[1.0, 0.5], [0.0, 1.0]]]))
    features = ImageFeatures(0, np.zeros((4, 2)))
    assert features.keypoint_count == 4
    assert not features.keypoints.flags.writeable


def test_matched_images_validate_references() -> None:
    intrinsic = Lens.PINHOLE.intrinsic()
    image = ImageFeatures(0, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="at least one"):
        _ = MatchedImages([], [image], ViewGraph(1, []))
    with pytest.raises(ValueError, match="intrinsic 1"):
        _ = MatchedImages(
            [intrinsic], [ImageFeatures(1, np.zeros((1, 2)))], ViewGraph(1, [])
        )
    with pytest.raises(ValueError, match="2 images"):
        _ = MatchedImages([intrinsic], [image, image], ViewGraph(3, []))
    with pytest.raises(ValueError, match="known focal lengths"):
        _ = MatchedImages([intrinsic], [image], ViewGraph(1, []), [True, False])
    assert MatchedImages(
        [intrinsic], [image], ViewGraph(1, [])
    ).is_focal_length_known == (True,)
    with pytest.raises(ValueError, match="keypoints below"):
        _ = MatchedImages(
            [intrinsic],
            [image, image],
            ViewGraph(2, [ImagePair(0, 1, np.array([[0, 2]]), None)]),
        )
    assert _images().image_count == 2


def test_keypoint_table_rows_covariances_and_rays() -> None:
    covariances = np.tile(np.diag([4.0, 9.0]), (3, 1, 1))
    images = _images(covariances)
    table = KeypointTable.from_images(images, standard_deviation=0.5)
    np.testing.assert_array_equal(table.offsets, [0, 3, 5])
    np.testing.assert_array_equal(
        table.rows(np.array([1, 0]), np.array([1, 2])), [4, 2]
    )
    np.testing.assert_allclose(
        table.covariances[[0, 4]], [np.diag([4.0, 9.0]), 0.25 * np.eye(2)]
    )
    rows = np.arange(5)
    rays, is_valid = table.rays(images.intrinsics, rows, np.array([0, 0, 0, 1, 1]))
    assert np.all(is_valid)
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)
    np.testing.assert_allclose(rays[:1], [[0.0, 0.0, 1.0]], atol=1e-12)
    for row, image in enumerate([0, 0, 0, 1, 1]):
        intrinsic = images.intrinsics[images.images[image].intrinsic_index]
        projected = intrinsic.project(rays[[row]])
        np.testing.assert_allclose(projected.pixels, table.pixels[[row]], atol=1e-6)
    with pytest.raises(ValueError, match="standard deviation"):
        _ = KeypointTable.from_images(images, standard_deviation=0.0)


def test_angular_resolution_is_inverse_focal_length() -> None:
    resolutions = AngularResolution.from_intrinsics(
        [Lens.PINHOLE.intrinsic(700.0), Lens.FISHEYE.intrinsic(700.0)]
    )
    np.testing.assert_allclose(resolutions, [1.0 / 700.0, 1.0 / 350.0])
