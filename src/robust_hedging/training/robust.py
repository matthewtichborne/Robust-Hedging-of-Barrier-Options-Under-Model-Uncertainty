"""Equal-budget multi-environment robust policy training."""

import math
from dataclasses import dataclass

import torch

from robust_hedging.policies.network import NeuralHedgePolicy
from robust_hedging.training.engine import (
    TorchHedgeBatch,
    differentiable_hedging_loss,
    policy_positions,
)
from robust_hedging.training.objectives import rockafellar_uryasev_cvar, smooth_worst_group


@dataclass(frozen=True)
class RobustTrainingResult:
    seed: int
    updates: int
    learning_rate: float
    batch_size_per_environment: int
    n_environments: int
    total_path_presentations: int
    beta: float
    initial_environment_cvars: tuple[float, ...]
    final_environment_cvars: tuple[float, ...]
    initial_objective: float
    final_objective: float


def _full_batch_cvars(
    policy: NeuralHedgePolicy,
    batches: tuple[TorchHedgeBatch, ...],
    *,
    cost_rate: float,
    confidence_level: float,
) -> torch.Tensor:
    values: list[torch.Tensor] = []
    for batch in batches:
        positions = policy_positions(policy, batch, cost_rate=cost_rate)
        loss = differentiable_hedging_loss(batch, positions, cost_rate=cost_rate)
        eta = torch.quantile(loss.detach(), confidence_level)
        values.append(rockafellar_uryasev_cvar(loss, eta, confidence_level=confidence_level))
    return torch.stack(values)


def train_robust_policy(
    policy: NeuralHedgePolicy,
    batches: tuple[TorchHedgeBatch, ...],
    *,
    cost_rate: float,
    updates: int,
    learning_rate: float,
    batch_size_per_environment: int,
    seed: int,
    beta: float,
    confidence_level: float = 0.95,
) -> RobustTrainingResult:
    """Train on fixed Heston environments using smooth worst-environment CVaR."""
    if len(batches) < 2:
        raise ValueError("robust training requires at least two environments")
    if updates <= 0 or batch_size_per_environment <= 0:
        raise ValueError("updates and per-environment batch size must be positive")
    if any(batch_size_per_environment > batch.n_paths for batch in batches):
        raise ValueError("per-environment batch size exceeds an environment batch")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        initial_cvars = _full_batch_cvars(
            policy, batches, cost_rate=cost_rate, confidence_level=confidence_level
        )
    initial_etas = []
    for batch in batches:
        with torch.no_grad():
            positions = policy_positions(policy, batch, cost_rate=cost_rate)
            loss = differentiable_hedging_loss(batch, positions, cost_rate=cost_rate)
            initial_etas.append(torch.quantile(loss, confidence_level))
    etas = torch.nn.Parameter(torch.stack(initial_etas))
    optimiser = torch.optim.Adam([*policy.parameters(), etas], lr=learning_rate)
    for _ in range(updates):
        risks: list[torch.Tensor] = []
        for index, batch in enumerate(batches):
            indices = torch.randint(
                0, batch.n_paths, (batch_size_per_environment,), generator=generator
            )
            active = batch.subset(indices)
            positions = policy_positions(policy, active, cost_rate=cost_rate)
            loss = differentiable_hedging_loss(active, positions, cost_rate=cost_rate)
            risks.append(
                rockafellar_uryasev_cvar(loss, etas[index], confidence_level=confidence_level)
            )
        objective = smooth_worst_group(torch.stack(risks), beta=beta)
        optimiser.zero_grad()
        objective.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
        optimiser.step()
    final_cvars = _full_batch_cvars(
        policy, batches, cost_rate=cost_rate, confidence_level=confidence_level
    ).detach()
    return RobustTrainingResult(
        seed=seed,
        updates=updates,
        learning_rate=learning_rate,
        batch_size_per_environment=batch_size_per_environment,
        n_environments=len(batches),
        total_path_presentations=(updates * batch_size_per_environment * len(batches)),
        beta=beta,
        initial_environment_cvars=tuple(float(value) for value in initial_cvars),
        final_environment_cvars=tuple(float(value) for value in final_cvars),
        initial_objective=float(smooth_worst_group(initial_cvars, beta=beta)),
        final_objective=float(smooth_worst_group(final_cvars, beta=beta)),
    )
