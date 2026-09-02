import numpy as np
import pytest

from robust_hedging.derivatives.vanilla import european_call_payoff
from robust_hedging.pricing.black_scholes import (
    black_scholes_call_greeks,
    black_scholes_call_price,
)


def test_vanilla_call_payoff() -> None:
    payoff = european_call_payoff(np.array([80.0, 100.0, 125.0]), strike=100.0)
    np.testing.assert_array_equal(payoff, np.array([0.0, 0.0, 25.0]))


def test_black_scholes_at_the_money_reference() -> None:
    price = black_scholes_call_price(s0=100.0, strike=100.0, maturity=1.0, r=0.0, q=0.0, sigma=0.2)
    assert price == pytest.approx(7.965567455405804, abs=1e-12)


def test_zero_volatility_price_is_discounted_intrinsic_value() -> None:
    price = black_scholes_call_price(
        s0=110.0, strike=100.0, maturity=1.0, r=0.03, q=0.01, sigma=0.0
    )
    assert price == pytest.approx(110.0 * np.exp(-0.01) - 100.0 * np.exp(-0.03))


def test_black_scholes_greeks_match_reference_values() -> None:
    greeks = black_scholes_call_greeks(
        spot=100.0,
        strike=100.0,
        time_to_maturity=1.0,
        r=0.05,
        q=0.02,
        sigma=0.2,
    )
    assert float(greeks.price) == pytest.approx(9.227005508154036, abs=1e-12)
    assert float(greeks.delta) == pytest.approx(0.586851146134764, abs=1e-12)
    assert float(greeks.gamma) == pytest.approx(0.018950578755008718, abs=1e-12)
    assert float(greeks.vega) == pytest.approx(37.901157510017434, abs=1e-12)
    assert float(greeks.theta) == pytest.approx(-5.089318913998333, abs=1e-12)
    assert float(greeks.rho) == pytest.approx(49.45810910532236, abs=1e-12)


def test_greeks_match_central_finite_differences() -> None:
    inputs = dict(strike=105.0, maturity=0.7, r=0.03, q=0.01, sigma=0.25)
    greeks = black_scholes_call_greeks(
        spot=100.0,
        strike=inputs["strike"],
        time_to_maturity=inputs["maturity"],
        r=inputs["r"],
        q=inputs["q"],
        sigma=inputs["sigma"],
    )
    spot_bump = 1e-2
    price_up = black_scholes_call_price(s0=100.0 + spot_bump, **inputs)
    price_mid = black_scholes_call_price(s0=100.0, **inputs)
    price_down = black_scholes_call_price(s0=100.0 - spot_bump, **inputs)
    finite_delta = (price_up - price_down) / (2.0 * spot_bump)
    finite_gamma = (price_up - 2.0 * price_mid + price_down) / spot_bump**2
    assert float(greeks.delta) == pytest.approx(finite_delta, rel=1e-7)
    assert float(greeks.gamma) == pytest.approx(finite_gamma, rel=2e-6)

    volatility_bump = 1e-5
    finite_vega = (
        black_scholes_call_price(
            s0=100.0, **(inputs | {"sigma": inputs["sigma"] + volatility_bump})
        )
        - black_scholes_call_price(
            s0=100.0, **(inputs | {"sigma": inputs["sigma"] - volatility_bump})
        )
    ) / (2.0 * volatility_bump)
    assert float(greeks.vega) == pytest.approx(finite_vega, rel=1e-8)

    rate_bump = 1e-5
    finite_rho = (
        black_scholes_call_price(s0=100.0, **(inputs | {"r": inputs["r"] + rate_bump}))
        - black_scholes_call_price(s0=100.0, **(inputs | {"r": inputs["r"] - rate_bump}))
    ) / (2.0 * rate_bump)
    assert float(greeks.rho) == pytest.approx(finite_rho, rel=1e-8)

    maturity_bump = 1e-5
    finite_maturity_derivative = (
        black_scholes_call_price(
            s0=100.0, **(inputs | {"maturity": inputs["maturity"] + maturity_bump})
        )
        - black_scholes_call_price(
            s0=100.0, **(inputs | {"maturity": inputs["maturity"] - maturity_bump})
        )
    ) / (2.0 * maturity_bump)
    assert float(greeks.theta) == pytest.approx(-finite_maturity_derivative, rel=1e-8)


def test_vectorised_greeks_broadcast_and_reject_boundaries() -> None:
    greeks = black_scholes_call_greeks(
        spot=np.array([[90.0], [110.0]]),
        strike=100.0,
        time_to_maturity=np.array([[1.0, 0.5, 0.1]]),
        r=0.0,
        q=0.0,
        sigma=0.2,
    )
    assert greeks.delta.shape == (2, 3)
    assert np.all((greeks.delta > 0.0) & (greeks.delta < 1.0))
    with pytest.raises(ValueError, match="time_to_maturity"):
        black_scholes_call_greeks(
            spot=100.0,
            strike=100.0,
            time_to_maturity=0.0,
            r=0.0,
            q=0.0,
            sigma=0.2,
        )
