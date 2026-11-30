import pytest
import torch

from robust_hedging.environments import HestonTrainingRanges, sample_heston_environments
from robust_hedging.risk import empirical_cvar, smooth_worst_group


def test_environment_sampler_is_reproducible_bounded_and_seed_sensitive() -> None:
    ranges = HestonTrainingRanges()
    first = sample_heston_environments(n_environments=100, seed=123, ranges=ranges)
    repeated = sample_heston_environments(n_environments=100, seed=123, ranges=ranges)
    different = sample_heston_environments(n_environments=100, seed=124, ranges=ranges)
    assert first == repeated
    assert first != different
    for parameters in first:
        assert ranges.volatility0[0] <= parameters.v0**0.5 <= ranges.volatility0[1]
        assert (
            ranges.long_run_volatility[0] <= parameters.theta**0.5 <= ranges.long_run_volatility[1]
        )
        assert ranges.kappa[0] <= parameters.kappa <= ranges.kappa[1]
        assert ranges.xi[0] <= parameters.xi <= ranges.xi[1]
        assert ranges.rho[0] <= parameters.rho <= ranges.rho[1]


def test_smooth_worst_group_is_normalized_and_approaches_maximum() -> None:
    risks = torch.tensor([1.0, 3.0])
    low_beta = smooth_worst_group(risks, beta=0.1)
    high_beta = smooth_worst_group(risks, beta=20.0)
    equal = smooth_worst_group(torch.tensor([2.0, 2.0]), beta=3.0)
    assert float(low_beta) < float(high_beta) < 3.0
    assert float(high_beta) > 2.9
    assert float(equal) == 2.0


def test_empirical_cvar_uses_the_upper_loss_tail() -> None:
    assert empirical_cvar([0.0, 1.0, 2.0, 3.0], 0.5) == pytest.approx(2.5)
    assert empirical_cvar([0.0, 2.0, 4.0], 0.5) == pytest.approx(10.0 / 3.0)
    assert empirical_cvar([1.0, 1.0, 1.0], 0.95) == pytest.approx(1.0)
