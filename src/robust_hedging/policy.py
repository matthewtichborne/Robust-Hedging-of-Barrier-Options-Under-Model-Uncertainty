"""Small shared feed-forward hedge policy."""

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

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


@dataclass(frozen=True)
class PolicySpecification:
    """Serializable architecture and output specification."""

    hidden_width: int = 32
    hidden_layers: int = 2
    position_bound: float = 2.0
    residual: bool = False
    variance_observable: bool = True

    def __post_init__(self) -> None:
        if self.hidden_width <= 0 or self.hidden_layers <= 0:
            raise ValueError("hidden dimensions must be positive")
        if self.position_bound <= 0.0:
            raise ValueError("position_bound must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class NeuralHedgePolicy(nn.Module):
    """Time-shared bounded policy, optionally residual to barrier delta."""

    def __init__(self, specification: PolicySpecification) -> None:
        super().__init__()
        self.specification = specification
        layers: list[nn.Module] = []
        input_width = len(POLICY_STATE_NAMES)
        for _ in range(specification.hidden_layers):
            layers.extend((nn.Linear(input_width, specification.hidden_width), nn.SiLU()))
            input_width = specification.hidden_width
        output = nn.Linear(input_width, 1)
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        layers.append(output)
        self.network = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, barrier_delta: torch.Tensor) -> torch.Tensor:
        raw = self.network(state).squeeze(-1)
        bound = self.specification.position_bound
        if self.specification.residual:
            anchor = torch.clamp(barrier_delta / bound, -0.999999, 0.999999)
            raw = raw + torch.atanh(anchor)
        return bound * torch.tanh(raw)
