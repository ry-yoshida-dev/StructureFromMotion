from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import Float64Array

from structure_from_motion import (
    CorrespondenceGraph,
    ModelState,
    StageTimer,
    StructureFromMotionPipeline,
)

from .scene_generator import SceneGenerator
from .synthetic_scene import SyntheticScene


@pytest.fixture(scope="session")
def scene() -> SyntheticScene:
    return SceneGenerator(image_count=16, point_count=400).generate()


@pytest.fixture(scope="session")
def graph(scene: SyntheticScene) -> CorrespondenceGraph:
    return StructureFromMotionPipeline().correspondences(scene.images, StageTimer())


def true_state(
    scene: SyntheticScene, graph: CorrespondenceGraph, images: list[int]
) -> ModelState:
    """Return a model with ``images`` registered at their true poses."""
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    for image in images:
        state.register(
            image,
            cast(Float64Array, scene.rotations[image]),
            cast(Float64Array, scene.translations[image]),
        )
    return state
