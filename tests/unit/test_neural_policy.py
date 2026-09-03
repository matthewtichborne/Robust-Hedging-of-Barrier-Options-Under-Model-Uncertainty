from pathlib import Path

import numpy as np
import torch

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.evaluation.environments import development_environment_paths
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification
from robust_hedging.training.checkpoints import load_policy_checkpoint, save_policy_checkpoint
from robust_hedging.training.engine import (
    differentiable_hedging_loss,
    policy_positions,
    prepare_torch_batch,
)
from robust_hedging.training.objectives import rockafellar_uryasev_cvar


def small_batch():
    paths = development_environment_paths("nominal_heston", n_paths=64, n_steps=3, seed=123)
    return prepare_torch_batch(paths, UpAndOutCall(100.0, 120.0, 0.25))


def test_cvar_matches_hand_calculation_and_loss_orientation() -> None:
    loss = torch.tensor([0.0, 1.0, 2.0, 3.0])
    eta = torch.tensor(1.0)
    assert float(rockafellar_uryasev_cvar(loss, eta, confidence_level=0.5)) == 2.5
    assert float(rockafellar_uryasev_cvar(-loss, -eta, confidence_level=0.5)) == -0.5


def test_gradient_flows_through_policy_and_cvar() -> None:
    torch.manual_seed(5)
    policy = NeuralHedgePolicy(PolicySpecification())
    batch = small_batch()
    positions = policy_positions(policy, batch, cost_rate=0.0005)
    loss = differentiable_hedging_loss(batch, positions, cost_rate=0.0005)
    objective = rockafellar_uryasev_cvar(loss, torch.tensor(1.0), confidence_level=0.8)
    objective.backward()  # type: ignore[no-untyped-call]
    gradients = [parameter.grad for parameter in policy.parameters()]
    assert all(gradient is not None for gradient in gradients)
    assert all(torch.isfinite(gradient).all() for gradient in gradients if gradient is not None)
    assert (
        sum(float(torch.sum(torch.abs(gradient))) for gradient in gradients if gradient is not None)
        > 0
    )


def test_cost_gradient_is_positive_when_the_policy_trades() -> None:
    batch = small_batch()
    positions = torch.full_like(batch.spot[:, :-1], 0.5)
    cost_rate = torch.tensor(0.0005, requires_grad=True)
    mean_loss = differentiable_hedging_loss(batch, positions, cost_rate=cost_rate).mean()
    mean_loss.backward()  # type: ignore[no-untyped-call]
    assert cost_rate.grad is not None
    assert float(cost_rate.grad) > 0.0


def test_policy_positions_are_bounded_and_zero_after_knockout() -> None:
    torch.manual_seed(7)
    policy = NeuralHedgePolicy(PolicySpecification(position_bound=0.75))
    batch = small_batch()
    batch.alive[0, 1:] = 0.0
    positions = policy_positions(policy, batch, cost_rate=0.0005)
    assert float(torch.max(torch.abs(positions)).detach()) <= 0.75
    np.testing.assert_array_equal(positions[0, 1:].detach().numpy(), 0.0)


def test_checkpoint_round_trip_reproduces_outputs(tmp_path: Path) -> None:
    torch.manual_seed(11)
    policy = NeuralHedgePolicy(PolicySpecification(residual=True))
    batch = small_batch()
    expected = policy_positions(policy, batch, cost_rate=0.0005).detach()
    checkpoint = tmp_path / "policy.pt"
    save_policy_checkpoint(policy, checkpoint)
    restored = load_policy_checkpoint(checkpoint)
    actual = policy_positions(restored, batch, cost_rate=0.0005).detach()
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
