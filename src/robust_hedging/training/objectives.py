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


def smooth_worst_group(risks: torch.Tensor, *, beta: float) -> torch.Tensor:
    """Aggregate group risks with a normalized smooth maximum."""
    if risks.ndim != 1 or risks.numel() == 0:
        raise ValueError("risks must be a non-empty vector")
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    return (
        torch.logsumexp(beta * risks, dim=0) / beta
        - torch.log(torch.as_tensor(risks.numel(), dtype=risks.dtype, device=risks.device)) / beta
    )
