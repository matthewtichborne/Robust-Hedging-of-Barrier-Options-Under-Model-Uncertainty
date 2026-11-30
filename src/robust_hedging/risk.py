"""Risk objectives for learned hedging."""

import numpy as np
import numpy.typing as npt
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


def empirical_cvar(loss: npt.ArrayLike, confidence_level: float = 0.95) -> float:
    """Return empirical expected shortfall for equally weighted seller losses."""
    values = np.asarray(loss, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("loss must be a non-empty finite vector")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    threshold = np.quantile(values, confidence_level, method="inverted_cdf")
    excess = np.maximum(values - threshold, 0.0).mean()
    return float(threshold + excess / (1.0 - confidence_level))
