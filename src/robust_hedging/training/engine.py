"""Deterministic direct neural hedge training on exogenous paths."""

import math
from dataclasses import dataclass

import numpy as np
import torch

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions
from robust_hedging.models.heston import HestonPaths
from robust_hedging.policies.network import NeuralHedgePolicy
from robust_hedging.policies.state import build_policy_state
from robust_hedging.training.objectives import rockafellar_uryasev_cvar


@dataclass(frozen=True)
class TorchHedgeBatch:
    """Validated exogenous path batch used by a policy."""

    spot: torch.Tensor
    variance: torch.Tensor
    alive: torch.Tensor
    payoff: torch.Tensor
    barrier_delta: torch.Tensor
    times: tuple[float, ...]
    contract: UpAndOutCall

    @property
    def n_paths(self) -> int:
        return int(self.spot.shape[0])

    def subset(self, indices: torch.Tensor) -> "TorchHedgeBatch":
        return TorchHedgeBatch(
            spot=self.spot[indices],
            variance=self.variance[indices],
            alive=self.alive[indices],
            payoff=self.payoff[indices],
            barrier_delta=self.barrier_delta[indices],
            times=self.times,
            contract=self.contract,
        )


@dataclass(frozen=True)
class TrainingResult:
    """Compact deterministic optimisation trace."""

    seed: int
    updates: int
    learning_rate: float
    batch_size: int
    initial_objective: float
    final_objective: float
    objective_history: tuple[float, ...]
    final_eta: float


def prepare_torch_batch(paths: HestonPaths, contract: UpAndOutCall) -> TorchHedgeBatch:
    """Convert validated NumPy paths into float64-independent float32 tensors."""
    if not np.isclose(paths.times[-1], contract.maturity, rtol=0.0, atol=1e-12):
        raise ValueError("path and contract maturities must match")
    alive = barrier_alive(paths.spot, barrier=contract.barrier)
    payoff = np.maximum(paths.spot[:, -1] - contract.strike, 0.0) * alive[:, -1]
    delta = barrier_call_delta_positions(
        spot=paths.spot,
        times=paths.times,
        contract=contract,
        rate=0.0,
        dividend_yield=0.0,
        sigma=0.2,
    )
    return TorchHedgeBatch(
        spot=torch.as_tensor(paths.spot, dtype=torch.float32),
        variance=torch.as_tensor(paths.variance, dtype=torch.float32),
        alive=torch.as_tensor(alive, dtype=torch.float32),
        payoff=torch.as_tensor(payoff, dtype=torch.float32),
        barrier_delta=torch.as_tensor(delta, dtype=torch.float32),
        times=tuple(float(value) for value in paths.times),
        contract=contract,
    )


def policy_positions(
    policy: NeuralHedgePolicy, batch: TorchHedgeBatch, *, cost_rate: float
) -> torch.Tensor:
    """Run the shared policy forward in chronological order."""
    if not math.isfinite(cost_rate) or cost_rate < 0.0:
        raise ValueError("cost_rate must be finite and non-negative")
    n_steps = batch.spot.shape[1] - 1
    previous = torch.zeros(batch.n_paths, dtype=batch.spot.dtype, device=batch.spot.device)
    positions: list[torch.Tensor] = []
    for step in range(n_steps):
        time_fraction = (batch.contract.maturity - batch.times[step]) / batch.contract.maturity
        state = build_policy_state(
            spot=batch.spot[:, step],
            variance=batch.variance[:, step],
            alive=batch.alive[:, step],
            previous_hedge=previous,
            barrier_delta=batch.barrier_delta[:, step],
            time_to_maturity_fraction=time_fraction,
            strike=batch.contract.strike,
            barrier=batch.contract.barrier,
            position_bound=policy.specification.position_bound,
            variance_scale=0.04,
            cost_rate=cost_rate,
            cost_scale=0.0005,
            variance_observable=policy.specification.variance_observable,
        )
        target = policy(state, batch.barrier_delta[:, step])
        target = target * batch.alive[:, step]
        positions.append(target)
        previous = target
    return torch.stack(positions, dim=1)


def differentiable_hedging_loss(
    batch: TorchHedgeBatch, positions: torch.Tensor, *, cost_rate: float | torch.Tensor
) -> torch.Tensor:
    """Return centred seller loss with differentiable gains and all trading costs."""
    if positions.shape != batch.spot[:, :-1].shape:
        raise ValueError("positions must have shape (paths, steps)")
    zero = torch.zeros((batch.n_paths, 1), dtype=positions.dtype, device=positions.device)
    trades = torch.cat(
        (zero + positions[:, :1], positions[:, 1:] - positions[:, :-1], -positions[:, -1:]),
        dim=1,
    )
    gains = torch.sum(positions * (batch.spot[:, 1:] - batch.spot[:, :-1]), dim=1)
    costs = cost_rate * torch.sum(batch.spot * torch.abs(trades), dim=1)
    centred_payoff = batch.payoff - torch.mean(batch.payoff).detach()
    return centred_payoff - gains + costs


def train_policy(
    policy: NeuralHedgePolicy,
    batch: TorchHedgeBatch,
    *,
    cost_rate: float,
    updates: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    confidence_level: float = 0.95,
) -> TrainingResult:
    """Train a policy and CVaR threshold with deterministic mini-batches."""
    if updates <= 0 or batch_size <= 0 or batch_size > batch.n_paths:
        raise ValueError("updates and batch_size must define a valid positive training run")
    if not math.isfinite(learning_rate) or learning_rate <= 0.0:
        raise ValueError("learning_rate must be finite and positive")
    torch.manual_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        initial_positions = policy_positions(policy, batch, cost_rate=cost_rate)
        initial_loss = differentiable_hedging_loss(batch, initial_positions, cost_rate=cost_rate)
        initial_eta = torch.quantile(initial_loss, confidence_level)
    eta = torch.nn.Parameter(initial_eta.detach().clone())
    optimiser = torch.optim.Adam([*policy.parameters(), eta], lr=learning_rate)
    history: list[float] = []
    for _ in range(updates):
        indices = torch.randint(0, batch.n_paths, (batch_size,), generator=generator)
        active = batch.subset(indices)
        positions = policy_positions(policy, active, cost_rate=cost_rate)
        loss = differentiable_hedging_loss(active, positions, cost_rate=cost_rate)
        objective = rockafellar_uryasev_cvar(loss, eta, confidence_level=confidence_level)
        optimiser.zero_grad()
        objective.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
        optimiser.step()
        history.append(float(objective.detach()))
    evaluation_positions = policy_positions(policy, batch, cost_rate=cost_rate)
    evaluation_loss = differentiable_hedging_loss(batch, evaluation_positions, cost_rate=cost_rate)
    evaluation_eta = torch.quantile(evaluation_loss.detach(), confidence_level)
    initial_objective = float(
        rockafellar_uryasev_cvar(initial_loss, initial_eta, confidence_level=confidence_level)
    )
    final_objective = float(
        rockafellar_uryasev_cvar(
            evaluation_loss, evaluation_eta, confidence_level=confidence_level
        ).detach()
    )
    return TrainingResult(
        seed=seed,
        updates=updates,
        learning_rate=learning_rate,
        batch_size=batch_size,
        initial_objective=initial_objective,
        final_objective=final_objective,
        objective_history=tuple(history),
        final_eta=float(evaluation_eta),
    )
