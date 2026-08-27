import numpy as np
import pytest

from robust_hedging.derivatives.vanilla import european_call_payoff
from robust_hedging.pricing.black_scholes import black_scholes_call_price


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
