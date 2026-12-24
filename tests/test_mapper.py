from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from structure_from_motion import (
    ConsensusEvaluator,
    ConsensusParameters,
    ConsensusSampling,
    IncrementalMapperParameters,
    InitializationParameters,
    InitialPairMethod,
    MappingResult,
    MappingStage,
    MatchedImages,
    NextViewMethod,
    NextViewParameters,
    RegistrationParameters,
    RelativePoseMethod,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    TwoViewParameters,
)

from .accuracy import Accuracy
from .camera_layout import CameraLayout
from .lens import Lens
from .point_layout import PointLayout
from .scene_generator import SceneGenerator
from .synthetic_scene import SyntheticScene


@dataclass(frozen=True)
class Scenario:
    """A synthetic scene and the accuracy its reconstruction must reach."""

    generator: SceneGenerator
    max_rotation_error_degrees: float
    max_center_error: float
    max_reprojection_error: float


SCENARIOS = {
    "orbit": Scenario(SceneGenerator(image_count=16, point_count=400), 0.1, 2e-3, 0.8),
    "orbit_planar": Scenario(
        SceneGenerator(image_count=16, point_count=400, point_layout=PointLayout.PLANE),
        0.1,
        2e-3,
        0.8,
    ),
    "forward_motion": Scenario(
        SceneGenerator(
            image_count=20, point_count=400, camera_layout=CameraLayout.FORWARD_MOTION
        ),
        0.1,
        3e-3,
        0.8,
    ),
    "forward_motion_planar": Scenario(
        SceneGenerator(
            image_count=20,
            point_count=400,
            camera_layout=CameraLayout.FORWARD_MOTION,
            point_layout=PointLayout.PLANE,
        ),
        0.1,
        3e-3,
        0.8,
    ),
    "radial_tangential": Scenario(
        SceneGenerator(image_count=16, point_count=400, lens=Lens.RADIAL_TANGENTIAL),
        0.15,
        2e-3,
        0.8,
    ),
    "fisheye_noisy_outliers": Scenario(
        SceneGenerator(
            image_count=16,
            point_count=400,
            lens=Lens.FISHEYE,
            noise_pixels=1.0,
            outlier_ratio=0.5,
        ),
        0.3,
        5e-3,
        1.5,
    ),
}


def _reconstruct(
    scene: SyntheticScene, parameters: StructureFromMotionParameters | None = None
) -> MappingResult:
    pipeline = StructureFromMotionPipeline(
        parameters or StructureFromMotionParameters()
    )
    return pipeline.reconstruct(scene.images)


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_scenario_accuracy(name: str) -> None:
    scenario = SCENARIOS[name]
    scene = scenario.generator.generate()
    result = _reconstruct(scene)
    assert result.registration_ratio == 1.0
    assert len(result.models) == 1
    model = result.models[0]
    accuracy = Accuracy.of(model, scene)
    assert accuracy.max_rotation_error_degrees < scenario.max_rotation_error_degrees
    assert accuracy.max_center_error < scenario.max_center_error
    assert model.mean_reprojection_error < scenario.max_reprojection_error
    assert model.point_count > 0.5 * scenario.generator.point_count


@pytest.fixture(scope="module")
def components_scene() -> SyntheticScene:
    return SceneGenerator(image_count=24, point_count=600, component_count=3).generate()


def test_disconnected_components(components_scene: SyntheticScene) -> None:
    result = _reconstruct(components_scene)
    assert [model.image_count for model in result.models] == [8, 8, 8]
    assert result.registration_ratio == 1.0
    for index, model in enumerate(result.models):
        components = components_scene.image_components[model.image_indices]
        assert len(np.unique(components)) == 1
        assert np.all(np.equal(result.image_models[model.image_indices], index))
        accuracy = Accuracy.of(model, components_scene)
        assert accuracy.max_rotation_error_degrees < 0.1
        assert accuracy.max_center_error < 2e-3


def test_max_model_count(components_scene: SyntheticScene) -> None:
    parameters = StructureFromMotionParameters(
        mapper=IncrementalMapperParameters(max_model_count=1)
    )
    result = _reconstruct(components_scene, parameters)
    assert len(result.models) == 1
    assert result.registered_image_count == 8
    assert int(np.count_nonzero(np.equal(result.image_models, -1))) == 16


@pytest.fixture(scope="module")
def small_scene() -> SyntheticScene:
    return SceneGenerator(image_count=12, point_count=300, seed=7).generate()


def test_deterministic(small_scene: SyntheticScene) -> None:
    first = _reconstruct(small_scene).models[0]
    second = _reconstruct(small_scene).models[0]
    assert np.array_equal(first.rotations, second.rotations)
    assert np.array_equal(first.translations, second.translations)
    assert np.array_equal(first.points, second.points)


@pytest.mark.parametrize(
    "parameters",
    [
        StructureFromMotionParameters(
            two_view=TwoViewParameters(method=RelativePoseMethod.EIGHT_POINT)
        ),
        StructureFromMotionParameters(
            two_view=TwoViewParameters(
                consensus=ConsensusParameters(
                    evaluator=ConsensusEvaluator.MSAC,
                    sampling=ConsensusSampling.UNIFORM,
                )
            )
        ),
        StructureFromMotionParameters(
            mapper=IncrementalMapperParameters(
                initialization=InitializationParameters(
                    method=InitialPairMethod.MOST_CONNECTED_IMAGE
                ),
                next_view=NextViewParameters(method=NextViewMethod.VISIBLE_POINT_COUNT),
                registration=RegistrationParameters(
                    consensus=ConsensusParameters(evaluator=ConsensusEvaluator.RANSAC)
                ),
            )
        ),
        StructureFromMotionParameters(
            mapper=IncrementalMapperParameters(
                next_view=NextViewParameters(method=NextViewMethod.VISIBLE_POINT_RATIO),
                registration=RegistrationParameters(
                    consensus=ConsensusParameters(evaluator=ConsensusEvaluator.LMEDS)
                ),
            )
        ),
    ],
    ids=["eight_point", "msac_uniform", "most_connected_ransac", "ratio_lmeds"],
)
def test_alternative_methods(
    small_scene: SyntheticScene, parameters: StructureFromMotionParameters
) -> None:
    result = _reconstruct(small_scene, parameters)
    assert result.registration_ratio == 1.0
    accuracy = Accuracy.of(result.models[0], small_scene)
    assert accuracy.max_rotation_error_degrees < 0.2
    assert accuracy.max_center_error < 5e-3


def test_focal_length_refinement(small_scene: SyntheticScene) -> None:
    images = MatchedImages(
        intrinsics=(Lens.PINHOLE.intrinsic(focal_length=735.0),),
        images=small_scene.images.images,
        matches=small_scene.images.matches,
    )
    result = StructureFromMotionPipeline().reconstruct(images)
    model = result.models[0]
    assert result.registration_ratio == 1.0
    assert abs(float(model.intrinsics[0].camera_model.fx) - 700.0) < 1.0
    assert Accuracy.of(model, small_scene).max_rotation_error_degrees < 0.1


def test_result_api(small_scene: SyntheticScene) -> None:
    result = _reconstruct(small_scene)
    model = result.models[0]
    assert result.registered_image_count == small_scene.images.matches.image_count
    assert len(model.extrinsics()) == model.image_count
    reconstruction, observations = model.bundle_adjustment_problem()
    assert reconstruction.points.shape == (model.point_count, 3)
    assert len(observations.image_indices) == model.observation_count
    assert np.all(model.track_lengths >= 2)
    assert model.mean_track_length >= 2.0
    assert np.all(model.reprojection_errors <= 4.0)
    assert model.camera_centers.shape == (model.image_count, 3)
    timings = result.timings
    assert timings.total == pytest.approx(
        sum(timings.of(stage) for stage in MappingStage)
    )
    assert timings.of(MappingStage.TWO_VIEW_ESTIMATION) > 0.0
    assert timings.of(MappingStage.REGISTRATION) > 0.0


def test_mapper_parameters_validate() -> None:
    with pytest.raises(ValueError, match="minimum model size"):
        _ = IncrementalMapperParameters(minimum_model_size=1)
