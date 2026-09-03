"""Dimensionless causal policy state."""

import torch

POLICY_STATE_NAMES = (
    "scaled_log_moneyness",
    "scaled_log_barrier_distance",
    "time_to_maturity_fraction",
    "scaled_variance",
    "alive",
    "scaled_previous_hedge",
    "scaled_cost_rate",
    "scaled_barrier_delta",
)


def build_policy_state(
    *,
    spot: torch.Tensor,
    variance: torch.Tensor,
    alive: torch.Tensor,
    previous_hedge: torch.Tensor,
    barrier_delta: torch.Tensor,
    time_to_maturity_fraction: float,
    strike: float,
    barrier: float,
    position_bound: float,
    variance_scale: float,
    cost_rate: float,
    cost_scale: float,
    variance_observable: bool = True,
) -> torch.Tensor:
    """Construct state from information available at one rebalance date."""
    if not (
        spot.shape == variance.shape == alive.shape == previous_hedge.shape == barrier_delta.shape
    ):
        raise ValueError("all policy-state vectors must have matching shapes")
    if position_bound <= 0.0 or variance_scale <= 0.0 or cost_scale <= 0.0:
        raise ValueError("state scales must be positive")
    scaled_variance = variance / variance_scale - 1.0
    if not variance_observable:
        scaled_variance = torch.zeros_like(scaled_variance)
    return torch.stack(
        (
            torch.log(spot / strike) / 0.20,
            torch.log(barrier / spot) / 0.20,
            torch.full_like(spot, time_to_maturity_fraction),
            scaled_variance,
            alive,
            previous_hedge / position_bound,
            torch.full_like(spot, cost_rate / cost_scale),
            barrier_delta / position_bound,
        ),
        dim=-1,
    )
