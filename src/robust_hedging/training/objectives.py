"""Risk objectives for learned hedging."""

import torch


def rockafellar_uryasev_cvar(
    loss: torch.Tensor, eta: torch.Tensor, *, confidence_level: float = 0.95
) -> torch.Tensor:
    """Return the differentiable Rockafellar--Uryasev CVaR objective."""
    if loss.ndim != 1 or loss.numel() == 0:
        raise ValueError("loss must be a non-empty vector")
    if eta.numel() != 1:
        raise ValueError("eta must be scalar")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    return eta.squeeze() + torch.mean(torch.relu(loss - eta)) / (1.0 - confidence_level)
