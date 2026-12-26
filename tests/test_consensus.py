from __future__ import annotations

import pytest
from multi_view_geometry import EpipolarResidualCalculator, FivePointRelativePoseSolver
from sample_consensus import (
    LmedsEvaluatorParameters,
    MagsacEvaluatorParameters,
    MsacEvaluatorParameters,
    ProsacSampler,
    RansacEvaluatorParameters,
    UniformSampler,
)

from structure_from_motion import (
    ConsensusParameters,
    EvaluatorMethod,
    SamplerMethod,
)


@pytest.mark.parametrize(
    ("evaluator", "config_type"),
    [
        (EvaluatorMethod.MAGSAC_PLUS_PLUS, MagsacEvaluatorParameters),
        (EvaluatorMethod.MSAC, MsacEvaluatorParameters),
        (EvaluatorMethod.RANSAC, RansacEvaluatorParameters),
        (EvaluatorMethod.LMEDS, LmedsEvaluatorParameters),
    ],
)
def test_runner_uses_evaluator(evaluator: EvaluatorMethod, config_type: type) -> None:
    runner = ConsensusParameters(evaluator=evaluator).runner(
        FivePointRelativePoseSolver(), EpipolarResidualCalculator(), 0.01, 7
    )
    assert isinstance(runner.evaluator, config_type)


@pytest.mark.parametrize(
    ("sampling", "sampler_type"),
    [
        (SamplerMethod.PROSAC, ProsacSampler),
        (SamplerMethod.UNIFORM, UniformSampler),
    ],
)
def test_runner_uses_sampling(sampling: SamplerMethod, sampler_type: type) -> None:
    parameters = ConsensusParameters(sampling=sampling, max_iterations=50)
    runner = parameters.runner(
        FivePointRelativePoseSolver(), EpipolarResidualCalculator(), 0.01, 7
    )
    assert isinstance(runner.sampler, sampler_type)
    assert runner.seed == 7
    assert runner.termination.max_iterations == 50


def test_runner_caps_iterations() -> None:
    parameters = ConsensusParameters(max_iterations=50)
    solver = FivePointRelativePoseSolver()
    residuals = EpipolarResidualCalculator()
    assert (
        parameters.runner(solver, residuals, 0.01, 0, 20).termination.max_iterations
        == 20
    )
    assert (
        parameters.runner(solver, residuals, 0.01, 0, 80).termination.max_iterations
        == 50
    )


def test_parameters_validate() -> None:
    with pytest.raises(ValueError, match="confidence"):
        _ = ConsensusParameters(confidence=1.0)
    with pytest.raises(ValueError, match="max iterations"):
        _ = ConsensusParameters(max_iterations=0)
