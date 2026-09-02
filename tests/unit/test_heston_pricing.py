import math

import pytest

from robust_hedging.models.heston import HestonParameters
from robust_hedging.pricing.black_scholes import black_scholes_call_price
from robust_hedging.pricing.heston_fourier import heston_call_price


def test_heston_pricer_reduces_to_black_scholes_for_constant_variance() -> None:
    parameters = HestonParameters(
        s0=100.0,
        v0=0.04,
        r=0.03,
        q=0.01,
        kappa=2.0,
        theta=0.04,
        xi=0.0,
        rho=-0.7,
        maturity=1.0,
    )
    expected = black_scholes_call_price(
        s0=100.0, strike=105.0, maturity=1.0, r=0.03, q=0.01, sigma=0.2
    )
    assert heston_call_price(parameters, strike=105.0) == pytest.approx(expected, abs=1e-12)


def test_heston_pricer_uses_exact_average_variance_in_deterministic_limit() -> None:
    parameters = HestonParameters(
        s0=100.0,
        v0=0.09,
        r=0.0,
        q=0.0,
        kappa=1.5,
        theta=0.04,
        xi=0.0,
        rho=0.0,
        maturity=0.75,
    )
    integrated = 0.04 * 0.75 + (0.09 - 0.04) * (1.0 - math.exp(-1.5 * 0.75)) / 1.5
    expected = black_scholes_call_price(
        s0=100.0,
        strike=100.0,
        maturity=0.75,
        r=0.0,
        q=0.0,
        sigma=math.sqrt(integrated / 0.75),
    )
    assert heston_call_price(parameters, strike=100.0) == pytest.approx(expected, abs=1e-12)


def test_heston_fourier_price_is_stable_to_integration_limit() -> None:
    parameters = HestonParameters(
        s0=100.0,
        v0=0.04,
        r=0.0,
        q=0.0,
        kappa=2.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        maturity=0.25,
    )
    price_200 = heston_call_price(parameters, strike=100.0, integration_limit=200.0)
    price_250 = heston_call_price(parameters, strike=100.0, integration_limit=250.0)
    price_300 = heston_call_price(parameters, strike=100.0, integration_limit=300.0)
    assert price_250 == pytest.approx(price_300, abs=2e-9)
    assert price_200 == pytest.approx(price_300, abs=2e-8)
