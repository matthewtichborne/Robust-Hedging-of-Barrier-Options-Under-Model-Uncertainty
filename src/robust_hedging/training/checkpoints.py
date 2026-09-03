"""Small reproducible neural-policy checkpoints."""

from pathlib import Path
from typing import Any

import torch

from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification


def save_policy_checkpoint(policy: NeuralHedgePolicy, path: Path) -> None:
    """Save architecture metadata and learned parameters."""
    payload: dict[str, Any] = {
        "specification": policy.specification.to_dict(),
        "state_dict": policy.state_dict(),
    }
    torch.save(payload, path)


def load_policy_checkpoint(path: Path) -> NeuralHedgePolicy:
    """Restore a CPU policy checkpoint exactly."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("invalid policy checkpoint")
    specification = PolicySpecification(**payload["specification"])
    policy = NeuralHedgePolicy(specification)
    policy.load_state_dict(payload["state_dict"])
    return policy
