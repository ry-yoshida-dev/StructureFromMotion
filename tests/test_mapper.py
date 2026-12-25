from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import cast, override

import numpy as np
import pytest
from array_type import Float64Array, IntegerArray
from camera_parameter import PinholeCameraModel, PixelOrigin, SingleIntrinsic
from view_graph import ImagePair, ViewGraph

from structure_from_motion import (
    ConsensusEvaluator,
    ConsensusParameters,
    ConsensusSampling,
    ImageFeatures,
    ImageRegistrar,
    IncrementalMapper,
    IncrementalMapperParameters,
    InitializationParameters,
    InitialPairMethod,
    MappingResult,
    MappingStage,
    MatchedImages,
    ModelState,
    NextViewMethod,
    NextViewParameters,
    NextViewSelector,
    PlanarAmbiguityResolver,
    PlanarResolutionMethod,
    RegistrationParameters,
    RelativePoseMethod,
    StageTimer,
    StructureFromMotionParameters,
    StructureFromMotionPipeline,
    TwoViewParameters,
)

from .accuracy import Accuracy
from .camera_layout import CameraLayout
from .lens import Lens
from .match_scoring import MatchScoring
from .outlier_structure import OutlierStructure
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


# Components of 8 images are below the default minimum model size of 10.
COMPONENT_PARAMETERS = StructureFromMotionParameters(
    mapper=IncrementalMapperParameters(minimum_model_size=8)
)


def test_disconnected_components(components_scene: SyntheticScene) -> None:
    result = _reconstruct(components_scene, COMPONENT_PARAMETERS)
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
        mapper=IncrementalMapperParameters(minimum_model_size=8, max_model_count=1)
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


@pytest.mark.parametrize("focal_length", [770.0, 840.0, 630.0])
@pytest.mark.parametrize(
    "generator",
    [
        SceneGenerator(image_count=12, point_count=300, seed=7),
        SceneGenerator(image_count=16, point_count=400, point_layout=PointLayout.PLANE),
    ],
    ids=["volume", "plane"],
)
def test_initial_focal_length_off(
    generator: SceneGenerator, focal_length: float
) -> None:
    # An initial focal length 10 % to 20 % off neither blocks the initialization
    # nor biases the model.
    scene = generator.generate()
    images = MatchedImages(
        intrinsics=(Lens.PINHOLE.intrinsic(focal_length=focal_length),),
        images=scene.images.images,
        matches=scene.images.matches,
    )
    result = StructureFromMotionPipeline().reconstruct(images)
    assert result.registration_ratio == 1.0
    model = result.models[0]
    assert abs(float(model.intrinsics[0].camera_model.fx) - 700.0) < 1.0
    assert Accuracy.of(model, scene).max_rotation_error_degrees < 0.1


@pytest.mark.parametrize("neighbor_count", [1, 2])
def test_forward_planar_chain_returns_no_wrong_model(neighbor_count: int) -> None:
    # The plane normals resolve every pair of the chain, but its neighbors see the
    # plane at under 2 degrees, below the smallest relaxed initial angle: no pair
    # starts a model. The twisted poses triangulate at 35 degrees and once grew a
    # model 91 degrees off.
    scene = SceneGenerator(
        image_count=16,
        point_count=400,
        camera_layout=CameraLayout.FORWARD_MOTION,
        point_layout=PointLayout.PLANE,
        neighbor_count=neighbor_count,
    ).generate()
    result = _reconstruct(scene)
    assert len(result.models) == 0
    assert np.all(np.equal(result.image_models, -1))


@pytest.mark.parametrize("seed", range(5))
def test_planar_strip_chain_is_reconstructed(seed: int) -> None:
    # An oblique aerial strip over a plane, each image matched with the next only:
    # no loop, so only the plane normals resolve the pairs.
    scene = SceneGenerator(
        image_count=16,
        point_count=400,
        camera_layout=CameraLayout.STRIP,
        point_layout=PointLayout.PLANE,
        neighbor_count=1,
        seed=seed,
    ).generate()
    result = _reconstruct(scene)
    assert result.registration_ratio == 1.0
    assert len(result.models) == 1
    assert Accuracy.of(result.models[0], scene).max_rotation_error_degrees < 0.5


def test_planar_strip_chain_fails_closed_on_loops() -> None:
    scene = SceneGenerator(
        image_count=16,
        point_count=400,
        camera_layout=CameraLayout.STRIP,
        point_layout=PointLayout.PLANE,
        neighbor_count=1,
    ).generate()
    parameters = StructureFromMotionParameters(
        two_view=TwoViewParameters(
            ambiguity_resolver=PlanarAmbiguityResolver(
                method=PlanarResolutionMethod.ROTATION_LOOPS
            )
        )
    )
    result = _reconstruct(scene, parameters)
    assert len(result.models) == 0


@pytest.mark.parametrize(
    "generator",
    [
        SceneGenerator(
            image_count=12,
            point_count=300,
            seed=7,
            outlier_ratio=0.6,
            match_scoring=MatchScoring.ABSENT,
        ),
        SceneGenerator(
            image_count=12,
            point_count=300,
            seed=7,
            outlier_ratio=0.5,
            match_scoring=MatchScoring.UNINFORMATIVE,
        ),
        SceneGenerator(
            image_count=12,
            point_count=300,
            seed=7,
            outlier_ratio=0.5,
            outlier_structure=OutlierStructure.REPETITIVE,
            match_scoring=MatchScoring.UNINFORMATIVE,
        ),
    ],
    ids=["unscored", "uninformative", "repetitive"],
)
def test_hard_outliers(generator: SceneGenerator) -> None:
    scene = generator.generate()
    result = _reconstruct(scene)
    assert result.registration_ratio == 1.0
    model = result.models[0]
    accuracy = Accuracy.of(model, scene)
    assert accuracy.max_rotation_error_degrees < 0.1
    assert accuracy.max_center_error < 2e-3
    assert model.mean_reprojection_error < 0.8


def test_repetitive_outliers_are_consistent() -> None:
    # Every pair confuses the same points, so the wrong matches form tracks.
    scene = SceneGenerator(
        image_count=6,
        point_count=300,
        outlier_ratio=0.5,
        outlier_structure=OutlierStructure.REPETITIVE,
    ).generate()
    for pair in scene.images.matches.pairs:
        first = scene.keypoint_points[pair.first_image][pair.matches[:, 0]]
        second = scene.keypoint_points[pair.second_image][pair.matches[:, 1]]
        is_wrong = np.not_equal(first, second)
        assert np.count_nonzero(is_wrong) > 0.3 * len(pair.matches)
        assert np.array_equal(first[is_wrong] ^ 1, second[is_wrong])


def test_duplicate_matches_change_nothing(small_scene: SyntheticScene) -> None:
    matches = small_scene.images.matches
    duplicated = ViewGraph(
        matches.image_count,
        [
            ImagePair(
                pair.first_image,
                pair.second_image,
                np.concatenate([pair.matches, pair.matches[::2]]),
                None,
                None
                if pair.match_scores is None
                else np.concatenate([pair.match_scores, pair.match_scores[::2]]),
            )
            for pair in matches.pairs
        ],
    )
    images = MatchedImages(
        intrinsics=small_scene.images.intrinsics,
        images=small_scene.images.images,
        matches=duplicated,
    )
    original = _reconstruct(small_scene).models[0]
    model = StructureFromMotionPipeline().reconstruct(images).models[0]
    assert np.array_equal(model.rotations, original.rotations)
    assert np.array_equal(model.points, original.points)


def _degenerate_inputs() -> dict[str, MatchedImages]:
    intrinsic = SingleIntrinsic(
        camera_model=PinholeCameraModel.create(fx=700.0, fy=700.0, cx=512.0, cy=384.0),
        image_size=np.array([1024, 768]),
        pixel_origin=PixelOrigin.CENTER,
    )
    generator = np.random.default_rng(0)
    keypoints = generator.uniform(0.0, 700.0, (100, 2))
    empty = np.zeros((0, 2))
    identity = np.stack([np.arange(100)] * 2, axis=1)

    def images(
        features: list[ImageFeatures], pairs: list[ImagePair[None]]
    ) -> MatchedImages:
        return MatchedImages(
            intrinsics=[intrinsic],
            images=features,
            matches=ViewGraph(len(features), pairs),
        )

    return {
        "no_image": images([], []),
        "one_image": images([ImageFeatures(0, keypoints)], []),
        "no_keypoints": images(
            [ImageFeatures(0, empty), ImageFeatures(0, empty)],
            [ImagePair(0, 1, np.zeros((0, 2), dtype=np.int64), None)],
        ),
        "random_matches": images(
            [
                ImageFeatures(0, keypoints),
                ImageFeatures(0, generator.uniform(0.0, 700.0, (100, 2))),
            ],
            [
                ImagePair(
                    0,
                    1,
                    np.stack([np.arange(100), generator.permutation(100)], 1),
                    None,
                )
            ],
        ),
        "zero_baseline": images(
            [ImageFeatures(0, keypoints) for _ in range(3)],
            [ImagePair(0, 1, identity, None), ImagePair(1, 2, identity, None)],
        ),
        "one_repeated_match": images(
            [ImageFeatures(0, keypoints), ImageFeatures(0, keypoints + 5.0)],
            [ImagePair(0, 1, np.zeros((40, 2), dtype=np.int64), None)],
        ),
    }


@pytest.mark.parametrize("name", list(_degenerate_inputs()))
def test_degenerate_inputs_give_no_model(name: str) -> None:
    images = _degenerate_inputs()[name]
    result = StructureFromMotionPipeline().reconstruct(images)
    assert result.models == ()
    assert np.all(np.equal(result.image_models, -1))
    assert result.registration_ratio == 0.0


def test_models_after_the_first_below_the_minimum_size_are_discarded(
    components_scene: SyntheticScene,
) -> None:
    # Each component grows a model of 8 images. As in COLMAP, the first is kept
    # whatever its size, and the others are discarded; their images stay
    # available, so the next relaxations start from them again.
    parameters = StructureFromMotionParameters(
        mapper=IncrementalMapperParameters(minimum_model_size=9)
    )
    result = _reconstruct(components_scene, parameters)
    assert [model.image_count for model in result.models] == [8]
    assert int(np.count_nonzero(result.image_models >= 0)) == 8


def test_minimum_model_size_follows_the_image_count() -> None:
    mapper = IncrementalMapperParameters().build_mapper()
    assert isinstance(mapper, IncrementalMapper)
    assert mapper.effective_minimum_model_size(100) == 10
    assert mapper.effective_minimum_model_size(10) == 5
    assert mapper.effective_minimum_model_size(2) == 2


@dataclass(frozen=True)
class _FailingRegistrar(ImageRegistrar):
    """A registrar that fails every image and records the attempts."""

    attempts: list[int] = field(default_factory=list[int])

    @override
    def register(self, state: ModelState, image: int) -> bool:
        self.attempts.append(image)
        state.record_failure(image)
        return False


class _AllImagesSelector(NextViewSelector):
    """A selector that ranks every unregistered image, ascending."""

    @override
    def rank(
        self, state: ModelState, minimum_visible_count: int, max_failure_count: int
    ) -> IntegerArray:
        is_untried = np.equal(state.registration_failures, 0)
        return np.flatnonzero(~state.is_registered & is_untried)

    @override
    def scores(self, state: ModelState, images: IntegerArray) -> Float64Array:
        return np.zeros(len(images))


@pytest.mark.parametrize(("minimum_model_size", "attempt_count"), [(10, 31), (2, 38)])
def test_small_models_give_up_after_failed_registrations(
    minimum_model_size: int, attempt_count: int
) -> None:
    # As COLMAP's kMinNumInitialRegTrials: a model of 2 images below the minimum
    # size stops after the 31st failure in a row; at the minimum size it tries all.
    scene = SceneGenerator(image_count=40, point_count=100).generate()
    graph = StructureFromMotionPipeline().correspondences(scene.images, StageTimer())
    state = ModelState(graph, np.ones(graph.image_count, dtype=np.bool_))
    for image in (0, 1):
        state.register(
            image,
            cast(Float64Array, scene.rotations[image]),
            cast(Float64Array, scene.translations[image]),
        )
    mapper = IncrementalMapperParameters(
        minimum_model_size=minimum_model_size
    ).build_mapper()
    assert isinstance(mapper, IncrementalMapper)
    registrar = _FailingRegistrar()
    mapper = dataclasses.replace(
        mapper, registrar=registrar, next_view_selector=_AllImagesSelector()
    )
    mapper.grow(state, StageTimer())
    assert len(registrar.attempts) == attempt_count


def test_result_api(small_scene: SyntheticScene) -> None:
    result = _reconstruct(small_scene)
    model = result.models[0]
    assert result.registered_image_count == small_scene.images.matches.image_count
    assert len(model.extrinsics()) == model.image_count
    reconstruction, observations = model.bundle_adjustment_problem()
    assert reconstruction.points.shape == (model.point_count, 3)
    assert len(observations.image_indices) == model.observation_count
    assert np.all(model.track_lengths >= 2)
    # Every image of the model keeps observations, and its points stay seen twice.
    assert np.all(np.bincount(model.observation_images) > 0)
    assert np.all(np.equal(result.image_models[model.image_indices], 0))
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
    with pytest.raises(ValueError, match="max model trial count"):
        _ = IncrementalMapperParameters(max_model_trial_count=0)
    with pytest.raises(ValueError, match="abandon trial count"):
        _ = IncrementalMapperParameters(abandon_trial_count=-1)
