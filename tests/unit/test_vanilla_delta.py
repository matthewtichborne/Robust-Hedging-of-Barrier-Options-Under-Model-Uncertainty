import numpy as np
import pytest

from robust_hedging.hedging.vanilla_delta import vanilla_call_delta_positions
from robust_hedging.models.gbm import GBMParameters, simulate_exact_gbm
from robust_hedging.pricing.black_scholes import black_scholes_call_greeks


def test_vanilla_delta_has_expected_shape_bounds_and_initial_value() -> None:
    parameters = GBMParameters(s0=100.0, r=0.01, q=0.0, sigma=0.2, maturity=0.25)
    paths = simulate_exact_gbm(parameters, n_paths=4, n_steps=7, seed=123)
    hedge = vanilla_call_delta_positions(
        spot=paths.spot,
        times=paths.times,
        strike=100.0,
        maturity=parameters.maturity,
        rate=parameters.r,
        dividend_yield=parameters.q,
        sigma=parameters.sigma,
    )
    expected_initial = black_scholes_call_greeks(
        spot=100.0,
        strike=100.0,
        time_to_maturity=0.25,
        r=0.01,
        q=0.0,
        sigma=0.2,
    ).delta
    assert hedge.shape == (4, 7)
    assert np.all((hedge >= 0.0) & (hedge <= 1.0))
    np.testing.assert_allclose(hedge[:, 0], expected_initial)


def test_vanilla_delta_requires_final_time_to_match_maturity() -> None:
    with pytest.raises(ValueError, match="maturity"):
        vanilla_call_delta_positions(
            spot=np.array([[100.0, 101.0]]),
            times=np.array([0.0, 0.5]),
            strike=100.0,
            maturity=1.0,
            rate=0.0,
            dividend_yield=0.0,
            sigma=0.2,
        )
