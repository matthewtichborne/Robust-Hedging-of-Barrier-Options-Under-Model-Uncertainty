"""Differentiable hedging objectives and training."""

from robust_hedging.training.engine import (
    TorchHedgeBatch,
    TrainingResult,
    differentiable_hedging_loss,
    policy_positions,
    prepare_torch_batch,
    train_policy,
)
from robust_hedging.training.environments import HestonTrainingRanges, sample_heston_environments
from robust_hedging.training.objectives import rockafellar_uryasev_cvar, smooth_worst_group
from robust_hedging.training.robust import RobustTrainingResult, train_robust_policy

__all__ = [
    "TorchHedgeBatch",
    "TrainingResult",
    "HestonTrainingRanges",
    "RobustTrainingResult",
    "differentiable_hedging_loss",
    "policy_positions",
    "prepare_torch_batch",
    "rockafellar_uryasev_cvar",
    "sample_heston_environments",
    "smooth_worst_group",
    "train_policy",
    "train_robust_policy",
]
