from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import IntegerArray

from structure_from_motion import (
    CorrespondenceGraph,
    ImageRegistrar,
    RegistrationParameters,
    TrackTriangulator,
)

from .conftest import true_state
from .synthetic_scene import SyntheticScene


def _at(counts: IntegerArray, index: int) -> int:
    return cast(list[int], counts.tolist())[index]


def test_registration_uses_its_inliers(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    visible = _at(state.visible_counts, 3)
    assert ImageRegistrar().register(state, 3)
    # The 2D-3D inliers join their points at once, as in COLMAP.
    used = _at(state.image_used_counts, 3)
    assert used >= RegistrationParameters().minimum_inlier_count
    assert used > 0.8 * visible
    assert np.allclose(state.rotations[3:4], scene.rotations[3:4], atol=2e-3)


def test_registration_failure_is_counted(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    state = true_state(scene, graph, [0, 1, 2])
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    registrar = ImageRegistrar(RegistrationParameters(minimum_inlier_count=100_000))
    assert registrar.register(state, 8) is False
    assert _at(state.registration_failures, 8) == 1
    assert _at(state.image_used_counts, 8) == 0
    assert not state.is_registered[8]


def test_parameters_validate() -> None:
    with pytest.raises(ValueError):
        _ = RegistrationParameters(minimum_inlier_count=0)
