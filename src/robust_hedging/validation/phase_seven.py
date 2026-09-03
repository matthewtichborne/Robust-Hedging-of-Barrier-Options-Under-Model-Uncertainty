"""Frozen equal-budget nominal versus parameter-robust validation for Phase 7."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.evaluation.environments import (
    DEVELOPMENT_ENVIRONMENT_IDS,
    development_environment_paths,
)
from robust_hedging.models.heston import HestonParameters
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification
from robust_hedging.training.engine import (
    differentiable_hedging_loss,
    policy_positions,
    prepare_torch_batch,
    train_policy,
)
from robust_hedging.training.environments import HestonTrainingRanges, sample_heston_environments
from robust_hedging.training.robust import train_robust_policy
from robust_hedging.validation.phase_five import empirical_cvar


@dataclass(frozen=True)
class PairedTrainingSummary:
    model_seed: int
    nominal_initial_cvar: float
    nominal_final_cvar: float
    robust_initial_objective: float
    robust_final_objective: float
    nominal_path_presentations: int
    robust_path_presentations: int


@dataclass(frozen=True)
class RobustnessComparison:
    environment_id: str
    evaluation_seed: int
    model_seed: int
    nominal_cvar_95: float
    robust_cvar_95: float
    robust_minus_nominal_cvar: float
    nominal_turnover: float
    robust_turnover: float


@dataclass(frozen=True)
class PhaseSevenValidationReport:
    n_steps: int
    updates: int
    parameter_count_nominal: int
    parameter_count_robust: int
    sampled_environment_count: int
    sampled_parameter_minima: dict[str, float]
    sampled_parameter_maxima: dict[str, float]
    feller_violation_fraction: float
    seed_sets_are_disjoint: bool
    sampler_is_reproducible: bool
    sampled_parameters_within_bounds: bool
    equal_compute_budget: bool
    maximum_post_knockout_abs_position: float
    training_results: tuple[PairedTrainingSummary, ...]
    comparisons: tuple[RobustnessComparison, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _turnover(positions: torch.Tensor) -> float:
    zero = torch.zeros((positions.shape[0], 1), dtype=positions.dtype)
    trades = torch.cat(
        (zero + positions[:, :1], positions[:, 1:] - positions[:, :-1], -positions[:, -1:]),
        dim=1,
    )
    return float(torch.mean(torch.sum(torch.abs(trades), dim=1)))


def validate_phase_seven(
    *,
    n_steps: int,
    updates: int,
    learning_rate: float,
    cost_rate: float,
    nominal_paths: int,
    robust_environments: int,
    robust_paths_per_environment: int,
    nominal_batch_size: int,
    robust_batch_size_per_environment: int,
    beta: float,
    model_seeds: tuple[int, ...],
    nominal_path_seeds: tuple[int, ...],
    sampler_seeds: tuple[int, ...],
    robust_path_seeds: tuple[tuple[int, ...], ...],
    evaluation_seeds: dict[str, int],
    n_evaluation_paths: int,
) -> PhaseSevenValidationReport:
    """Train paired policies and compare them on identical disclosed paths."""
    n_runs = len(model_seeds)
    if n_runs < 3 or not (
        len(nominal_path_seeds) == len(sampler_seeds) == len(robust_path_seeds) == n_runs
    ):
        raise ValueError("Phase 7 requires three or more aligned seed sets")
    if any(len(seeds) != robust_environments for seeds in robust_path_seeds):
        raise ValueError("each run must provide one path seed per robust environment")
    if set(evaluation_seeds) != set(DEVELOPMENT_ENVIRONMENT_IDS):
        raise ValueError("evaluation seeds must cover every disclosed environment")
    contract = UpAndOutCall(100.0, 120.0, 0.25)
    all_seed_values = [
        *model_seeds,
        *nominal_path_seeds,
        *sampler_seeds,
        *(seed for seeds in robust_path_seeds for seed in seeds),
        *evaluation_seeds.values(),
    ]
    seed_sets_are_disjoint = len(set(all_seed_values)) == len(all_seed_values)
    specification = PolicySpecification()
    ranges = HestonTrainingRanges()
    nominal_policies: list[NeuralHedgePolicy] = []
    robust_policies: list[NeuralHedgePolicy] = []
    summaries: list[PairedTrainingSummary] = []
    all_sampled: list[HestonParameters] = []

    for run in range(n_runs):
        sampled = sample_heston_environments(
            n_environments=robust_environments, seed=sampler_seeds[run], ranges=ranges
        )
        all_sampled.extend(sampled)
        robust_batches = tuple(
            prepare_torch_batch(
                simulate_heston_qe(
                    parameters,
                    n_paths=robust_paths_per_environment,
                    n_steps=n_steps,
                    seed=path_seed,
                ),
                contract,
            )
            for parameters, path_seed in zip(sampled, robust_path_seeds[run], strict=True)
        )
        nominal_batch = prepare_torch_batch(
            development_environment_paths(
                "nominal_heston",
                n_paths=nominal_paths,
                n_steps=n_steps,
                seed=nominal_path_seeds[run],
            ),
            contract,
        )
        torch.manual_seed(model_seeds[run])
        nominal_policy = NeuralHedgePolicy(specification)
        torch.manual_seed(model_seeds[run])
        robust_policy = NeuralHedgePolicy(specification)
        nominal_result = train_policy(
            nominal_policy,
            nominal_batch,
            cost_rate=cost_rate,
            updates=updates,
            learning_rate=learning_rate,
            batch_size=nominal_batch_size,
            seed=model_seeds[run],
        )
        robust_result = train_robust_policy(
            robust_policy,
            robust_batches,
            cost_rate=cost_rate,
            updates=updates,
            learning_rate=learning_rate,
            batch_size_per_environment=robust_batch_size_per_environment,
            seed=model_seeds[run],
            beta=beta,
        )
        nominal_policies.append(nominal_policy)
        robust_policies.append(robust_policy)
        summaries.append(
            PairedTrainingSummary(
                model_seed=model_seeds[run],
                nominal_initial_cvar=nominal_result.initial_objective,
                nominal_final_cvar=nominal_result.final_objective,
                robust_initial_objective=robust_result.initial_objective,
                robust_final_objective=robust_result.final_objective,
                nominal_path_presentations=updates * nominal_batch_size,
                robust_path_presentations=robust_result.total_path_presentations,
            )
        )

    values = {
        "volatility0": np.array([math.sqrt(parameters.v0) for parameters in all_sampled]),
        "long_run_volatility": np.array(
            [math.sqrt(parameters.theta) for parameters in all_sampled]
        ),
        "kappa": np.array([parameters.kappa for parameters in all_sampled]),
        "xi": np.array([parameters.xi for parameters in all_sampled]),
        "rho": np.array([parameters.rho for parameters in all_sampled]),
    }
    minima = {name: float(np.min(value)) for name, value in values.items()}
    maxima = {name: float(np.max(value)) for name, value in values.items()}
    sampled_within_bounds = all(
        getattr(ranges, name)[0] <= minima[name] <= maxima[name] <= getattr(ranges, name)[1]
        for name in values
    )
    repeated = sample_heston_environments(
        n_environments=robust_environments, seed=sampler_seeds[0], ranges=ranges
    )
    sampler_is_reproducible = tuple(all_sampled[:robust_environments]) == repeated
    feller_violation_fraction = float(
        np.mean([parameters.feller_ratio < 1.0 for parameters in all_sampled])
    )
    nominal_count = sum(parameter.numel() for parameter in nominal_policies[0].parameters())
    robust_count = sum(parameter.numel() for parameter in robust_policies[0].parameters())
    equal_compute = nominal_count == robust_count and all(
        summary.nominal_path_presentations == summary.robust_path_presentations
        for summary in summaries
    )

    comparisons: list[RobustnessComparison] = []
    maximum_post_knockout = 0.0
    for environment_id in DEVELOPMENT_ENVIRONMENT_IDS:
        evaluation_seed = evaluation_seeds[environment_id]
        batch = prepare_torch_batch(
            development_environment_paths(
                environment_id,
                n_paths=n_evaluation_paths,
                n_steps=n_steps,
                seed=evaluation_seed,
            ),
            contract,
        )
        inactive = batch.alive[:, :-1] == 0.0
        for model_seed, nominal_policy, robust_policy in zip(
            model_seeds, nominal_policies, robust_policies, strict=True
        ):
            with torch.no_grad():
                nominal_positions = policy_positions(nominal_policy, batch, cost_rate=cost_rate)
                robust_positions = policy_positions(robust_policy, batch, cost_rate=cost_rate)
                nominal_loss = differentiable_hedging_loss(
                    batch, nominal_positions, cost_rate=cost_rate
                ).numpy()
                robust_loss = differentiable_hedging_loss(
                    batch, robust_positions, cost_rate=cost_rate
                ).numpy()
            if torch.any(inactive):
                maximum_post_knockout = max(
                    maximum_post_knockout,
                    float(torch.max(torch.abs(nominal_positions[inactive]))),
                    float(torch.max(torch.abs(robust_positions[inactive]))),
                )
            nominal_cvar = empirical_cvar(nominal_loss)
            robust_cvar = empirical_cvar(robust_loss)
            comparisons.append(
                RobustnessComparison(
                    environment_id=environment_id,
                    evaluation_seed=evaluation_seed,
                    model_seed=model_seed,
                    nominal_cvar_95=nominal_cvar,
                    robust_cvar_95=robust_cvar,
                    robust_minus_nominal_cvar=robust_cvar - nominal_cvar,
                    nominal_turnover=_turnover(nominal_positions),
                    robust_turnover=_turnover(robust_positions),
                )
            )

    finite = all(
        math.isfinite(value)
        for comparison in comparisons
        for value in (
            comparison.nominal_cvar_95,
            comparison.robust_cvar_95,
            comparison.nominal_turnover,
            comparison.robust_turnover,
        )
    )
    passed = (
        seed_sets_are_disjoint
        and sampler_is_reproducible
        and sampled_within_bounds
        and equal_compute
        and maximum_post_knockout == 0.0
        and finite
        and all(
            summary.nominal_final_cvar < summary.nominal_initial_cvar
            and summary.robust_final_objective < summary.robust_initial_objective
            for summary in summaries
        )
    )
    return PhaseSevenValidationReport(
        n_steps=n_steps,
        updates=updates,
        parameter_count_nominal=nominal_count,
        parameter_count_robust=robust_count,
        sampled_environment_count=len(all_sampled),
        sampled_parameter_minima=minima,
        sampled_parameter_maxima=maxima,
        feller_violation_fraction=feller_violation_fraction,
        seed_sets_are_disjoint=seed_sets_are_disjoint,
        sampler_is_reproducible=sampler_is_reproducible,
        sampled_parameters_within_bounds=sampled_within_bounds,
        equal_compute_budget=equal_compute,
        maximum_post_knockout_abs_position=maximum_post_knockout,
        training_results=tuple(summaries),
        comparisons=tuple(comparisons),
        passed=passed,
    )
