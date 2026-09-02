import numpy as np
import pytest

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.hedging.minimum_variance import (
    FEATURE_NAMES,
    MinimumVarianceHedge,
    fit_minimum_variance_hedge,
    minimum_variance_positions,
    minimum_variance_state_features,
)
from robust_hedging.validation.phase_five import empirical_cvar


def test_state_features_are_current_state_only_and_dimensionless() -> None:
    features = minimum_variance_state_features(
        spot=np.array([100.0, 110.0]),
        variance=np.array([0.04, 0.09]),
        barrier_delta=np.array([0.2, -0.1]),
        strike=100.0,
        variance_scale=0.04,
    )
    assert features.shape == (2, len(FEATURE_NAMES))
    np.testing.assert_allclose(features[0], [1.0, 0.0, 0.2])
    np.testing.assert_allclose(features[1], [1.0, 1.25, -0.1])


def test_one_step_fit_recovers_linear_call_liability_hedge() -> None:
    increments = np.linspace(-4.0, 4.0, 4001)
    spot = np.column_stack((np.full(increments.size, 100.0), 100.0 + increments))
    variance = np.full_like(spot, 0.04)
    hedge = fit_minimum_variance_hedge(
        spot=spot,
        variance=variance,
        times=np.array([0.0, 0.25]),
        contract=UpAndOutCall(strike=90.0, barrier=1000.0, maturity=0.25),
        rate=0.0,
        dividend_yield=0.0,
        reference_sigma=0.2,
        variance_scale=0.04,
        ridge_alpha=1e-10,
    )
    positions = minimum_variance_positions(
        hedge, spot=spot, variance=variance, times=np.array([0.0, 0.25])
    )
    np.testing.assert_allclose(positions[:, 0], 1.0, atol=1e-5)


def test_evaluation_is_chronological_and_zero_after_knockout() -> None:
    contract = UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25)
    hedge = MinimumVarianceHedge(
        hedge_coefficients=np.ones((3, len(FEATURE_NAMES))),
        ridge_alpha=1e-4,
        contract=contract,
        rate=0.0,
        dividend_yield=0.0,
        reference_sigma=0.2,
        variance_scale=0.04,
        position_lower=-2.0,
        position_upper=2.0,
    )
    first = np.array([[100.0, 105.0, 110.0, 115.0], [100.0, 121.0, 90.0, 80.0]])
    changed_future = first.copy()
    changed_future[:, 2:] = [[119.0, 70.0], [200.0, 300.0]]
    variance = np.full_like(first, 0.04)
    times = np.linspace(0.0, 0.25, 4)
    first_positions = minimum_variance_positions(hedge, spot=first, variance=variance, times=times)
    changed_positions = minimum_variance_positions(
        hedge, spot=changed_future, variance=variance, times=times
    )
    np.testing.assert_array_equal(first_positions[:, :2], changed_positions[:, :2])
    assert first_positions[1, 1] == 0.0
    assert changed_positions[1, 1] == 0.0


def test_empirical_cvar_uses_loss_orientation_and_exact_tail_count() -> None:
    assert empirical_cvar(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.6) == pytest.approx(4.5)
    assert empirical_cvar(-np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 0.6) == pytest.approx(-1.5)


def test_fit_rejects_unmodelled_dividend_cashflows() -> None:
    spot = np.array([[100.0, 101.0], [100.0, 99.0]])
    with pytest.raises(ValueError, match="zero dividend"):
        fit_minimum_variance_hedge(
            spot=spot,
            variance=np.full_like(spot, 0.04),
            times=np.array([0.0, 0.25]),
            contract=UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25),
            rate=0.0,
            dividend_yield=0.01,
            reference_sigma=0.2,
            variance_scale=0.04,
            ridge_alpha=1e-4,
        )
