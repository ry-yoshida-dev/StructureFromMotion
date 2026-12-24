from __future__ import annotations

from dataclasses import dataclass, field

from sample_consensus import (
    IterativeRefitLocalOptimizer,
    LocalOptimizer,
    LoPlusLocalOptimizer,
    ProsacSampler,
    ResidualCalculator,
    SACRunner,
    Sampler,
    Solver,
    TerminationCriterion,
    UniformSampler,
)

from .evaluator import ConsensusEvaluator
from .sampling import ConsensusSampling


def _final_optimizer() -> LocalOptimizer:
    return IterativeRefitLocalOptimizer(iterations=10)


@dataclass(frozen=True)
class ConsensusParameters:
    """
    Settings of the sample consensus runs of one stage.

    Runners cost microseconds to build, so each run gets its own. Each run of a
    stage starts its random generator from the same seed, so its result depends
    on its data only, not on the order of the runs.

    Parameters
    ----------
    evaluator : ConsensusEvaluator, default ConsensusEvaluator.MAGSAC_PLUS_PLUS
        How models are ranked.
    sampling : ConsensusSampling, default ConsensusSampling.PROSAC
        How minimal samples are drawn. For PROSAC, the caller orders the rows
        from the most to the least reliable.
    confidence : float, default 0.9999
        Probability of having drawn an all-inlier sample before stopping. COLMAP
        runs LO-RANSAC at 0.999 for two-view geometry and 0.99999 for the
        absolute pose, with at least 100 trials and three times the trials its
        confidence asks for; this package instead runs MAGSAC++ with PROSAC and
        local optimization at one confidence for every stage, and takes no
        minimum of trials.
    max_iterations : int, default 10000
        Most minimal samples per run, COLMAP's ``max_num_trials`` of two-view
        geometry and absolute pose.
    local_optimizer : LocalOptimizer, optional
        Polishing of every new best model; defaults to LO+.
    final_optimizer : LocalOptimizer, optional
        Polishing of the winning model; defaults to ten iterative re-fits.

    Raises
    ------
    ValueError
        If the confidence is not in (0, 1) or the iterations are not positive.
    """

    evaluator: ConsensusEvaluator = ConsensusEvaluator.MAGSAC_PLUS_PLUS
    sampling: ConsensusSampling = ConsensusSampling.PROSAC
    confidence: float = 0.9999
    max_iterations: int = 10_000
    local_optimizer: LocalOptimizer = field(default_factory=LoPlusLocalOptimizer)
    final_optimizer: LocalOptimizer = field(default_factory=_final_optimizer)

    def __post_init__(self) -> None:
        """Validate the settings."""
        if not 0.0 < self.confidence < 1.0:
            raise ValueError(
                f"Invalid confidence: must lie in (0, 1), got {self.confidence}."
            )
        if self.max_iterations < 1:
            raise ValueError(
                f"Invalid max iterations: must be positive, got {self.max_iterations}."
            )

    def runner[DataT, ModelT](
        self,
        solver: Solver[DataT, ModelT],
        residual_calculator: ResidualCalculator,
        threshold: float,
        seed: int,
        max_iterations: int | None = None,
    ) -> SACRunner[DataT, ModelT]:
        """
        Build a runner for one inlier threshold.

        Parameters
        ----------
        solver : Solver
            Minimal and weighted solver.
        residual_calculator : ResidualCalculator
            Residuals matching the solver.
        threshold : float
            Largest residual of an inlier.
        seed : int
            Seed of the random generator; the pipeline passes its one seed to every
            stage.
        max_iterations : int, optional
            Most samples drawn, when fewer than :attr:`max_iterations` suffice for
            the question the run answers.
        """
        sampler: Sampler = (
            ProsacSampler() if self.sampling.is_ranked else UniformSampler()
        )
        return SACRunner(
            solver=solver,
            residual_calculator=residual_calculator,
            evaluator_config=self.evaluator.config(threshold),
            sampler=sampler,
            local_optimizer=self.local_optimizer,
            final_optimizer=self.final_optimizer,
            termination=TerminationCriterion(
                confidence=self.confidence,
                max_iterations=min(
                    self.max_iterations,
                    self.max_iterations if max_iterations is None else max_iterations,
                ),
            ),
            seed=seed,
        )
