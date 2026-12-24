from __future__ import annotations

import pytest
from multi_view_geometry import EpipolarResidualCalculator, FivePointRelativePoseSolver
from sample_consensus import (
    LmedsEvaluatorConfig,
    MagsacEvaluatorConfig,
    MsacEvaluatorConfig,
    ProsacSampler,
    RansacEvaluatorConfig,
    UniformSampler,
)

from structure_from_motion import (
    ConsensusEvaluator,
    ConsensusParameters,
    ConsensusSampling,
)


@pytest.mark.parametrize(
    ("evaluator", "config_type"),
    [
        (ConsensusEvaluator.MAGSAC_PLUS_PLUS, MagsacEvaluatorConfig),
        (ConsensusEvaluator.MSAC, MsacEvaluatorConfig),
        (ConsensusEvaluator.RANSAC, RansacEvaluatorConfig),
        (ConsensusEvaluator.LMEDS, LmedsEvaluatorConfig),
    ],
)
def test_evaluator_builds_its_config(
    evaluator: ConsensusEvaluator, config_type: type
) -> None:
    assert isinstance(evaluator.config(0.01), config_type)
    assert evaluator.is_threshold_used is (evaluator is not ConsensusEvaluator.LMEDS)


@pytest.mark.parametrize(
    ("sampling", "sampler_type"),
    [
        (ConsensusSampling.PROSAC, ProsacSampler),
        (ConsensusSampling.UNIFORM, UniformSampler),
    ],
)
def test_runner_uses_sampling(sampling: ConsensusSampling, sampler_type: type) -> None:
    parameters = ConsensusParameters(sampling=sampling, max_iterations=50)
    runner = parameters.runner(
        FivePointRelativePoseSolver(), EpipolarResidualCalculator(), 0.01, 7
    )
    assert isinstance(runner.sampler, sampler_type)
    assert runner.seed == 7
    assert runner.termination.max_iterations == 50
    assert sampling.is_ranked is (sampling is ConsensusSampling.PROSAC)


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
