import math

import numpy as np
import pytest

from robust_hedging.models.bates import BatesDrivers, BatesParameters, simulate_bates
from robust_hedging.models.heston import HestonDrivers, HestonParameters
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.pricing.bates_fourier import bates_call_price
from robust_hedging.pricing.heston_fourier import heston_call_price


def parameters(**overrides: float) -> BatesParameters:
    jump = dict(jump_intensity=1.0, mean_log_jump=-0.08, jump_volatility=0.12)
    jump.update(overrides)
    return BatesParameters(
        heston=HestonParameters(
            s0=100.0,
            v0=0.04,
            r=0.0,
            q=0.0,
            kappa=2.0,
            theta=0.04,
            xi=0.5,
            rho=-0.7,
            maturity=0.25,
        ),
        **jump,
    )


def test_bates_compensator_and_parameter_validation() -> None:
    expected = math.exp(-0.08 + 0.5 * 0.12**2) - 1.0
    assert parameters().relative_jump_compensator == pytest.approx(expected)
    with pytest.raises(ValueError, match="non-negative"):
        parameters(jump_intensity=-1.0)


def test_bates_is_reproducible_positive_and_nonnegative() -> None:
    first = simulate_bates(parameters(), n_paths=1000, n_steps=21, seed=42)
    second = simulate_bates(parameters(), n_paths=1000, n_steps=21, seed=42)
    np.testing.assert_array_equal(first.spot, second.spot)
    np.testing.assert_array_equal(first.variance, second.variance)
    np.testing.assert_array_equal(first.jump_count, second.jump_count)
    assert np.min(first.spot) > 0.0
    assert np.min(first.variance) >= 0.0


def test_bates_aggregates_multiple_normal_log_jumps_exactly() -> None:
    heston = parameters().heston
    drivers = BatesDrivers(
        heston=HestonDrivers(
            variance_normal=np.zeros((1, 2)),
            spot_independent_normal=np.zeros((1, 2)),
            variance_uniform=np.full((1, 2), 0.5),
        ),
        jump_count=np.array([[0, 4]], dtype=np.int64),
        jump_normal=np.array([[9.0, 0.5]]),
    )
    paths = simulate_bates(parameters(), n_paths=1, n_steps=2, drivers=drivers)
    np.testing.assert_allclose(paths.log_jump, [[0.0, 4 * -0.08 + 2 * 0.12 * 0.5]])
    diffusion = simulate_heston_qe(heston, n_paths=1, n_steps=2, drivers=drivers.heston)
    compensated_jump = np.sum(paths.log_jump) - (
        parameters().jump_intensity * parameters().relative_jump_compensator * heston.maturity
    )
    assert paths.spot[0, -1] / diffusion.spot[0, -1] == pytest.approx(math.exp(compensated_jump))
    assert paths.variance.shape == (1, 3)
    assert heston.maturity == 0.25


def test_zero_intensity_is_bit_exact_heston_limit() -> None:
    zero = parameters(jump_intensity=0.0)
    bates = simulate_bates(zero, n_paths=500, n_steps=21, seed=99)
    heston = simulate_heston_qe(zero.heston, n_paths=500, n_steps=21, seed=99)
    np.testing.assert_array_equal(bates.spot, heston.spot)
    np.testing.assert_array_equal(bates.variance, heston.variance)
    assert bates_call_price(zero, strike=100.0) == pytest.approx(
        heston_call_price(zero.heston, strike=100.0), abs=1e-10
    )


def test_bates_fourier_price_is_stable_to_integration_limit() -> None:
    price_200 = bates_call_price(parameters(), strike=100.0, integration_limit=200.0)
    price_250 = bates_call_price(parameters(), strike=100.0, integration_limit=250.0)
    price_300 = bates_call_price(parameters(), strike=100.0, integration_limit=300.0)
    assert price_200 == pytest.approx(price_300, abs=2e-8)
    assert price_250 == pytest.approx(price_300, abs=2e-9)
