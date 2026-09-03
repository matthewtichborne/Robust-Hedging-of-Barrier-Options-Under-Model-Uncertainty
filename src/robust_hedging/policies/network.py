"""Small shared feed-forward hedge policy."""

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from robust_hedging.policies.state import POLICY_STATE_NAMES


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
