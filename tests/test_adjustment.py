from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from array_type import Float64Array
from camera_parameter import CameraModel, PinholeCameraModel

from structure_from_motion import (
    AdjustmentParameters,
    AdjustmentScheduler,
    CorrespondenceGraph,
    IntrinsicRefinementParameters,
    ModelAdjuster,
    TrackTriangulator,
)

from .axis_rotation import AxisRotation
from .conftest import true_state
from .lens import Lens
from .synthetic_scene import SyntheticScene


def _centers(rotations: Float64Array, translations: Float64Array) -> Float64Array:
    return -cast(Float64Array, np.einsum("nji,nj->ni", rotations, translations))


def _model(lens: Lens) -> CameraModel:
    return lens.intrinsic().camera_model


def test_intrinsic_refinement_fixes_parameters() -> None:
    model = _model(Lens.RADIAL_TANGENTIAL)
    names = set(model.parameter_names())
    fixed = IntrinsicRefinementParameters(
        refined_extra_parameters=("k1",)
    ).fixed_parameters(model)
    assert names - set(fixed) == {"fx", "fy", "k1"}
    linear_count = len(model.LINEAR_PARAMETER_NAMES)
    values = cast(list[float], np.asarray(model.parameters).tolist())
    # By default, the extra parameters in use are refined, the zero ones fixed.
    extra = {
        name
        for name, value in zip(
            model.parameter_names()[linear_count:],
            values[linear_count:],
            strict=True,
        )
        if value != 0.0
    }
    assert {"k1", "k2"} <= extra < names
    fixed = IntrinsicRefinementParameters(
        is_focal_length_refined=False, is_principal_point_refined=True
    ).fixed_parameters(model)
    assert names - set(fixed) == {"cx", "cy"} | extra
    assert (
        names - set(IntrinsicRefinementParameters().fixed_parameters(model))
        == {
            "fx",
            "fy",
        }
        | extra
    )


def test_equal_focal_lengths_are_tied() -> None:
    model = _model(Lens.RADIAL_TANGENTIAL)
    tie = ("fx", "fy")
    assert IntrinsicRefinementParameters().tied_parameters(model) == (tie,)
    assert (
        IntrinsicRefinementParameters(
            is_equal_focal_length_shared=False
        ).tied_parameters(model)
        == ()
    )
    assert (
        IntrinsicRefinementParameters(is_focal_length_refined=False).tied_parameters(
            model
        )
        == ()
    )
    unequal = PinholeCameraModel.create(fx=700.0, fy=705.0, cx=512.0, cy=384.0)
    assert IntrinsicRefinementParameters().tied_parameters(unequal) == ()


def test_intrinsic_refinement_rejects_unknown_parameter() -> None:
    with pytest.raises(ValueError, match="refined extra parameter"):
        _ = IntrinsicRefinementParameters(
            refined_extra_parameters=("k9",)
        ).fixed_parameters(_model(Lens.PINHOLE))


def test_scheduler(scene: SyntheticScene, graph: CorrespondenceGraph) -> None:
    scheduler = AdjustmentScheduler(AdjustmentParameters())
    state = true_state(scene, graph, list(range(10)))
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    assert scheduler.is_global_due(state)
    scheduler.record_global(state)
    assert not scheduler.has_grown(state)
    assert not scheduler.is_global_due(state)
    state.register(
        10,
        cast(Float64Array, scene.rotations[10]),
        cast(Float64Array, scene.translations[10]),
    )
    assert scheduler.has_grown(state)
    assert scheduler.is_global_due(state)


def test_local_images(scene: SyntheticScene, graph: CorrespondenceGraph) -> None:
    state = true_state(scene, graph, list(range(12)))
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    images = ModelAdjuster(AdjustmentParameters(local_image_count=3)).local_images(
        state, 5
    )
    assert images[0] == 5
    assert len(images) == 4
    members = cast(list[int], images.tolist())
    assert set(members) <= set(range(12))
    # The adjacent orbit images share the most points.
    assert {4, 6} <= set(members[1:])


def test_global_adjustment_restores_perturbed_poses(
    scene: SyntheticScene, graph: CorrespondenceGraph
) -> None:
    images = list(range(6))
    state = true_state(scene, graph, images)
    _ = TrackTriangulator().create_points(
        state, np.arange(graph.observations.track_count), 4.0
    )
    # Perturb every image but the gauge anchor, the first registered one.
    moved = np.arange(2, 6)
    turn = AxisRotation.matrix(2, 0.3)
    state.set_poses(
        moved,
        turn @ scene.rotations[moved],
        scene.translations[moved] + np.array([0.02, -0.01, 0.0]),
    )
    ModelAdjuster().adjust_global(state)
    np.testing.assert_allclose(state.rotations[:1], scene.rotations[:1], atol=1e-12)
    np.testing.assert_allclose(
        state.translations[:1], scene.translations[:1], atol=1e-12
    )
    centers = _centers(state.rotations[images], state.translations[images])
    true_centers = _centers(scene.rotations[images], scene.translations[images])
    assert np.max(np.linalg.norm(centers - true_centers, axis=1)) < 1e-2
    assert np.max(np.abs(state.rotations[images] - scene.rotations[images])) < 2e-3


def test_small_models_are_adjusted_more_strictly() -> None:
    # COLMAP's AdjustGlobalBundle below kMinNumRegFramesForFastBA = 10 frames.
    adjuster = ModelAdjuster()
    usual = adjuster.parameters.global_adjuster
    assert adjuster.global_adjuster(10) == usual
    strict = adjuster.global_adjuster(9)
    assert strict.function_tolerance == pytest.approx(usual.function_tolerance / 10)
    assert strict.parameter_tolerance == pytest.approx(usual.parameter_tolerance / 10)
    assert strict.gradient_tolerance == pytest.approx(usual.gradient_tolerance / 10)
    assert strict.max_iterations == 2 * usual.max_iterations
    assert strict.max_linear_iterations == 2 * usual.max_linear_iterations
    assert strict.loss == usual.loss
    disabled = ModelAdjuster(AdjustmentParameters(small_model_image_count=0))
    assert disabled.global_adjuster(2) == usual


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="global image ratio"):
        _ = AdjustmentParameters(global_image_ratio=1.0)
    with pytest.raises(ValueError, match="local image count"):
        _ = AdjustmentParameters(local_image_count=-1)
    with pytest.raises(ValueError, match="small model image count"):
        _ = AdjustmentParameters(small_model_image_count=-1)
