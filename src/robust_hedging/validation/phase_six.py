"""Frozen nominal neural-hedge smoke validation for Phase 6."""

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
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions
from robust_hedging.hedging.vanilla_delta import vanilla_call_delta_positions
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification
from robust_hedging.training.engine import (
    TorchHedgeBatch,
    differentiable_hedging_loss,
    policy_positions,
    prepare_torch_batch,
    train_policy,
)
from robust_hedging.validation.phase_five import empirical_cvar


@dataclass(frozen=True)
class NominalTrainingSummary:
    policy_seed: int
    path_seed: int
    initial_objective: float
    final_objective: float


@dataclass(frozen=True)
class NeuralBenchmarkResult:
    environment_id: str
    evaluation_seed: int
    strategy: str
    policy_seed: int | None
    centered_loss_cvar_95: float
    pnl_standard_deviation: float
    mean_turnover: float
    saturation_rate: float


@dataclass(frozen=True)
class PhaseSixValidationReport:
    n_steps: int
    n_training_paths: int
    n_evaluation_paths: int
    updates: int
    batch_size: int
    learning_rate: float
    cost_rate: float
    parameter_count: int
    training_results: tuple[NominalTrainingSummary, ...]
    overfit_initial_objective: float
    overfit_final_objective: float
    nominal_evaluation_cvar_mean: float
    nominal_evaluation_cvar_standard_deviation: float
    maximum_abs_position: float
    maximum_post_knockout_abs_position: float
    benchmark_results: tuple[NeuralBenchmarkResult, ...]
    seed_sets_are_disjoint: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _new_policy(specification: PolicySpecification, seed: int) -> NeuralHedgePolicy:
    torch.manual_seed(seed)
    return NeuralHedgePolicy(specification)


def _turnover(batch: TorchHedgeBatch, positions: torch.Tensor) -> float:
    zero = torch.zeros((batch.n_paths, 1), dtype=positions.dtype)
    trades = torch.cat(
        (zero + positions[:, :1], positions[:, 1:] - positions[:, :-1], -positions[:, -1:]),
        dim=1,
    )
    return float(torch.mean(torch.sum(torch.abs(trades), dim=1)))


def _metric_row(
    *,
    environment_id: str,
    evaluation_seed: int,
    strategy: str,
    policy_seed: int | None,
    batch: TorchHedgeBatch,
    positions: torch.Tensor,
    cost_rate: float,
    position_bound: float,
) -> NeuralBenchmarkResult:
    loss = differentiable_hedging_loss(batch, positions, cost_rate=cost_rate).detach().numpy()
    pnl = -loss
    return NeuralBenchmarkResult(
        environment_id=environment_id,
        evaluation_seed=evaluation_seed,
        strategy=strategy,
        policy_seed=policy_seed,
        centered_loss_cvar_95=empirical_cvar(loss),
        pnl_standard_deviation=float(np.std(pnl, ddof=1)),
        mean_turnover=_turnover(batch, positions),
        saturation_rate=float(np.mean(np.abs(positions.detach().numpy()) >= 0.99 * position_bound)),
    )


def validate_phase_six(
    *,
    n_steps: int,
    n_training_paths: int,
    n_evaluation_paths: int,
    updates: int,
    batch_size: int,
    learning_rate: float,
    cost_rate: float,
    policy_seeds: tuple[int, ...],
    training_path_seeds: tuple[int, ...],
    evaluation_seeds: dict[str, int],
    overfit_seed: int,
) -> PhaseSixValidationReport:
    """Train several nominal policies and compare on common disclosed paths."""
    if len(policy_seeds) < 3 or len(policy_seeds) != len(training_path_seeds):
        raise ValueError("provide at least three paired policy and training-path seeds")
    if set(evaluation_seeds) != set(DEVELOPMENT_ENVIRONMENT_IDS):
        raise ValueError("evaluation seeds must cover the disclosed development suite")
    all_seeds = [*policy_seeds, *training_path_seeds, *evaluation_seeds.values(), overfit_seed]
    seed_sets_are_disjoint = len(set(all_seeds)) == len(all_seeds)
    contract = UpAndOutCall(100.0, 120.0, 0.25)
    specification = PolicySpecification(
        hidden_width=32,
        hidden_layers=2,
        position_bound=2.0,
        residual=False,
        variance_observable=True,
    )
    policies: list[NeuralHedgePolicy] = []
    training_results: list[NominalTrainingSummary] = []
    for policy_seed, path_seed in zip(policy_seeds, training_path_seeds, strict=True):
        paths = development_environment_paths(
            "nominal_heston", n_paths=n_training_paths, n_steps=n_steps, seed=path_seed
        )
        batch = prepare_torch_batch(paths, contract)
        policy = _new_policy(specification, policy_seed)
        result = train_policy(
            policy,
            batch,
            cost_rate=cost_rate,
            updates=updates,
            learning_rate=learning_rate,
            batch_size=batch_size,
            seed=policy_seed,
        )
        policies.append(policy)
        training_results.append(
            NominalTrainingSummary(
                policy_seed=policy_seed,
                path_seed=path_seed,
                initial_objective=result.initial_objective,
                final_objective=result.final_objective,
            )
        )

    overfit_paths = development_environment_paths(
        "nominal_heston", n_paths=128, n_steps=n_steps, seed=overfit_seed
    )
    overfit_batch = prepare_torch_batch(overfit_paths, contract)
    overfit_policy = _new_policy(specification, overfit_seed + 1)
    overfit = train_policy(
        overfit_policy,
        overfit_batch,
        cost_rate=cost_rate,
        updates=200,
        learning_rate=learning_rate,
        batch_size=128,
        seed=overfit_seed + 1,
    )

    rows: list[NeuralBenchmarkResult] = []
    maximum_abs_position = 0.0
    maximum_post_knockout = 0.0
    nominal_cvars: list[float] = []
    for environment_id in DEVELOPMENT_ENVIRONMENT_IDS:
        evaluation_seed = evaluation_seeds[environment_id]
        paths = development_environment_paths(
            environment_id,
            n_paths=n_evaluation_paths,
            n_steps=n_steps,
            seed=evaluation_seed,
        )
        batch = prepare_torch_batch(paths, contract)
        alive = batch.alive[:, :-1]
        vanilla = (
            torch.as_tensor(
                vanilla_call_delta_positions(
                    spot=paths.spot,
                    times=paths.times,
                    strike=100.0,
                    maturity=0.25,
                    rate=0.0,
                    dividend_yield=0.0,
                    sigma=0.2,
                ),
                dtype=torch.float32,
            )
            * alive
        )
        barrier = torch.as_tensor(
            barrier_call_delta_positions(
                spot=paths.spot,
                times=paths.times,
                contract=contract,
                rate=0.0,
                dividend_yield=0.0,
                sigma=0.2,
            ),
            dtype=torch.float32,
        )
        for name, positions in (("vanilla_delta", vanilla), ("barrier_delta", barrier)):
            positions = torch.clamp(positions, -2.0, 2.0)
            rows.append(
                _metric_row(
                    environment_id=environment_id,
                    evaluation_seed=evaluation_seed,
                    strategy=name,
                    policy_seed=None,
                    batch=batch,
                    positions=positions,
                    cost_rate=cost_rate,
                    position_bound=2.0,
                )
            )
        for policy_seed, policy in zip(policy_seeds, policies, strict=True):
            with torch.no_grad():
                positions = policy_positions(policy, batch, cost_rate=cost_rate)
            maximum_abs_position = max(maximum_abs_position, float(torch.max(torch.abs(positions))))
            inactive_values = torch.abs(positions[alive == 0.0])
            if inactive_values.numel():
                maximum_post_knockout = max(
                    maximum_post_knockout, float(torch.max(inactive_values))
                )
            row = _metric_row(
                environment_id=environment_id,
                evaluation_seed=evaluation_seed,
                strategy="nominal_neural",
                policy_seed=policy_seed,
                batch=batch,
                positions=positions,
                cost_rate=cost_rate,
                position_bound=2.0,
            )
            rows.append(row)
            if environment_id == "nominal_heston":
                nominal_cvars.append(row.centered_loss_cvar_95)

    nominal_mean = float(np.mean(nominal_cvars))
    nominal_standard_deviation = float(np.std(nominal_cvars, ddof=1))
    parameter_count = sum(parameter.numel() for parameter in policies[0].parameters())
    passed = (
        seed_sets_are_disjoint
        and all(
            result.final_objective < 0.90 * result.initial_objective for result in training_results
        )
        and overfit.final_objective < 0.70 * overfit.initial_objective
        and nominal_standard_deviation / abs(nominal_mean) <= 0.20
        and maximum_abs_position <= specification.position_bound + 1e-6
        and maximum_post_knockout == 0.0
        and all(
            math.isfinite(row.centered_loss_cvar_95)
            and math.isfinite(row.pnl_standard_deviation)
            and math.isfinite(row.mean_turnover)
            for row in rows
        )
    )
    return PhaseSixValidationReport(
        n_steps=n_steps,
        n_training_paths=n_training_paths,
        n_evaluation_paths=n_evaluation_paths,
        updates=updates,
        batch_size=batch_size,
        learning_rate=learning_rate,
        cost_rate=cost_rate,
        parameter_count=parameter_count,
        training_results=tuple(training_results),
        overfit_initial_objective=overfit.initial_objective,
        overfit_final_objective=overfit.final_objective,
        nominal_evaluation_cvar_mean=nominal_mean,
        nominal_evaluation_cvar_standard_deviation=nominal_standard_deviation,
        maximum_abs_position=maximum_abs_position,
        maximum_post_knockout_abs_position=maximum_post_knockout,
        benchmark_results=tuple(rows),
        seed_sets_are_disjoint=seed_sets_are_disjoint,
        passed=passed,
    )
