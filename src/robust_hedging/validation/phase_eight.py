"""Bounded, fully logged Phase 8 development study."""

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import torch

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.evaluation.environments import (
    DEVELOPMENT_ENVIRONMENT_IDS,
    development_environment_paths,
)
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification
from robust_hedging.training.engine import (
    differentiable_hedging_loss,
    policy_positions,
    prepare_torch_batch,
)
from robust_hedging.training.environments import sample_heston_environments
from robust_hedging.training.robust import train_robust_policy
from robust_hedging.validation.phase_five import empirical_cvar


@dataclass(frozen=True)
class DevelopmentTrialSpecification:
    trial_id: str
    hidden_width: int = 32
    hidden_layers: int = 2
    residual: bool = False
    variance_observable: bool = True
    beta: float = 1.0
    learning_rate: float = 0.002
    updates: int = 120
    training_cost_rate: float = 0.0005
    n_steps: int = 21


@dataclass(frozen=True)
class DevelopmentTrialResult:
    specification: DevelopmentTrialSpecification
    status: str
    error: str | None
    parameter_count: int | None
    initial_training_objective: float | None
    final_training_objective: float | None
    mean_development_cvar_95: float | None
    worst_development_cvar_95: float | None
    mean_turnover: float | None
    environment_cvars: dict[str, float] | None


@dataclass(frozen=True)
class PhaseEightValidationReport:
    trial_count: int
    completed_trial_count: int
    failed_trial_count: int
    model_seed: int
    sampler_seed: int
    evaluation_cost_rate: float
    selections: dict[str, str]
    trials: tuple[DevelopmentTrialResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def frozen_development_trials() -> tuple[DevelopmentTrialSpecification, ...]:
    """Return the predeclared baseline and nine one-factor alternatives."""
    baseline = DevelopmentTrialSpecification(trial_id="baseline")
    return (
        baseline,
        replace(baseline, trial_id="architecture_64", hidden_width=64),
        replace(baseline, trial_id="residual", residual=True),
        replace(baseline, trial_id="variance_hidden", variance_observable=False),
        replace(baseline, trial_id="beta_0_5", beta=0.5),
        replace(baseline, trial_id="beta_2", beta=2.0),
        replace(baseline, trial_id="learning_rate_0_001", learning_rate=0.001),
        replace(baseline, trial_id="updates_80", updates=80),
        replace(baseline, trial_id="train_cost_zero", training_cost_rate=0.0),
        replace(baseline, trial_id="steps_63", n_steps=63),
    )


def _turnover(positions: torch.Tensor) -> float:
    zero = torch.zeros((positions.shape[0], 1), dtype=positions.dtype)
    trades = torch.cat(
        (zero + positions[:, :1], positions[:, 1:] - positions[:, :-1], -positions[:, -1:]),
        dim=1,
    )
    return float(torch.mean(torch.sum(torch.abs(trades), dim=1)))


def _select(completed: dict[str, DevelopmentTrialResult], candidates: tuple[str, ...]) -> str:
    available = [completed[trial_id] for trial_id in candidates if trial_id in completed]
    if not available:
        return "none_completed"
    winner = min(
        available,
        key=lambda result: (
            math.inf
            if result.worst_development_cvar_95 is None
            else result.worst_development_cvar_95
        ),
    )
    return winner.specification.trial_id


def validate_phase_eight(
    *,
    trials: tuple[DevelopmentTrialSpecification, ...],
    model_seed: int,
    sampler_seed: int,
    robust_path_seeds: tuple[int, ...],
    evaluation_seeds: dict[str, int],
    paths_per_training_environment: int,
    minibatch_per_environment: int,
    n_evaluation_paths: int,
    evaluation_cost_rate: float,
) -> PhaseEightValidationReport:
    """Run every frozen trial and apply the predeclared one-factor selection rule."""
    if len(trials) != 10 or len({trial.trial_id for trial in trials}) != len(trials):
        raise ValueError("Phase 8 requires the ten unique frozen trials")
    if len(robust_path_seeds) != 4:
        raise ValueError("Phase 8 requires four robust training environments")
    if set(evaluation_seeds) != set(DEVELOPMENT_ENVIRONMENT_IDS):
        raise ValueError("evaluation seeds must cover the disclosed suite")
    all_seeds = [model_seed, sampler_seed, *robust_path_seeds, *evaluation_seeds.values()]
    if len(set(all_seeds)) != len(all_seeds):
        raise ValueError("all Phase 8 seed roles must be disjoint")

    contract = UpAndOutCall(100.0, 120.0, 0.25)
    parameters = sample_heston_environments(n_environments=4, seed=sampler_seed)
    steps_used = tuple(sorted({trial.n_steps for trial in trials}))
    training_batches = {
        steps: tuple(
            prepare_torch_batch(
                simulate_heston_qe(
                    environment,
                    n_paths=paths_per_training_environment,
                    n_steps=steps,
                    seed=path_seed,
                ),
                contract,
            )
            for environment, path_seed in zip(parameters, robust_path_seeds, strict=True)
        )
        for steps in steps_used
    }
    evaluation_batches = {
        (steps, environment_id): prepare_torch_batch(
            development_environment_paths(
                environment_id,
                n_paths=n_evaluation_paths,
                n_steps=steps,
                seed=evaluation_seeds[environment_id],
            ),
            contract,
        )
        for steps in steps_used
        for environment_id in DEVELOPMENT_ENVIRONMENT_IDS
    }

    results: list[DevelopmentTrialResult] = []
    for trial in trials:
        try:
            specification = PolicySpecification(
                hidden_width=trial.hidden_width,
                hidden_layers=trial.hidden_layers,
                residual=trial.residual,
                variance_observable=trial.variance_observable,
            )
            torch.manual_seed(model_seed)
            policy = NeuralHedgePolicy(specification)
            training = train_robust_policy(
                policy,
                training_batches[trial.n_steps],
                cost_rate=trial.training_cost_rate,
                updates=trial.updates,
                learning_rate=trial.learning_rate,
                batch_size_per_environment=minibatch_per_environment,
                seed=model_seed,
                beta=trial.beta,
            )
            environment_cvars: dict[str, float] = {}
            turnovers: list[float] = []
            for environment_id in DEVELOPMENT_ENVIRONMENT_IDS:
                batch = evaluation_batches[(trial.n_steps, environment_id)]
                with torch.no_grad():
                    positions = policy_positions(policy, batch, cost_rate=evaluation_cost_rate)
                    loss = differentiable_hedging_loss(
                        batch, positions, cost_rate=evaluation_cost_rate
                    ).numpy()
                environment_cvars[environment_id] = empirical_cvar(loss)
                turnovers.append(_turnover(positions))
            results.append(
                DevelopmentTrialResult(
                    specification=trial,
                    status="completed",
                    error=None,
                    parameter_count=sum(parameter.numel() for parameter in policy.parameters()),
                    initial_training_objective=training.initial_objective,
                    final_training_objective=training.final_objective,
                    mean_development_cvar_95=float(np.mean(list(environment_cvars.values()))),
                    worst_development_cvar_95=float(np.max(list(environment_cvars.values()))),
                    mean_turnover=float(np.mean(turnovers)),
                    environment_cvars=environment_cvars,
                )
            )
        except (ValueError, RuntimeError, FloatingPointError) as error:
            results.append(
                DevelopmentTrialResult(
                    specification=trial,
                    status="failed",
                    error=f"{type(error).__name__}: {error}",
                    parameter_count=None,
                    initial_training_objective=None,
                    final_training_objective=None,
                    mean_development_cvar_95=None,
                    worst_development_cvar_95=None,
                    mean_turnover=None,
                    environment_cvars=None,
                )
            )

    completed = {
        result.specification.trial_id: result for result in results if result.status == "completed"
    }
    selections = {
        "architecture": _select(completed, ("baseline", "architecture_64")),
        "policy_form": _select(completed, ("baseline", "residual")),
        "variance_observability": _select(completed, ("baseline", "variance_hidden")),
        "robust_beta": _select(completed, ("baseline", "beta_0_5", "beta_2")),
        "learning_rate": _select(completed, ("baseline", "learning_rate_0_001")),
        "training_duration": _select(completed, ("baseline", "updates_80")),
        "training_cost": _select(completed, ("baseline", "train_cost_zero")),
        "rebalance_frequency": _select(completed, ("baseline", "steps_63")),
    }
    completed_count = len(completed)
    finite = all(
        result.mean_development_cvar_95 is not None
        and math.isfinite(result.mean_development_cvar_95)
        and result.worst_development_cvar_95 is not None
        and math.isfinite(result.worst_development_cvar_95)
        and result.mean_turnover is not None
        and math.isfinite(result.mean_turnover)
        for result in results
        if result.status == "completed"
    )
    passed = (
        completed_count >= 8
        and finite
        and set(selections)
        == {
            "architecture",
            "policy_form",
            "variance_observability",
            "robust_beta",
            "learning_rate",
            "training_duration",
            "training_cost",
            "rebalance_frequency",
        }
        and all(selection != "none_completed" for selection in selections.values())
    )
    return PhaseEightValidationReport(
        trial_count=len(results),
        completed_trial_count=completed_count,
        failed_trial_count=len(results) - completed_count,
        model_seed=model_seed,
        sampler_seed=sampler_seed,
        evaluation_cost_rate=evaluation_cost_rate,
        selections=selections,
        trials=tuple(results),
        passed=passed,
    )
