import numpy as np
import pytest

from robust_hedging.pricing.barrier_bs import black_scholes_up_and_out_call
from robust_hedging.pricing.barrier_reference import up_and_out_call_price_quadrature
from robust_hedging.pricing.black_scholes import black_scholes_call_price


@pytest.mark.parametrize("spot", [80.0, 90.0, 100.0, 110.0, 119.0])
def test_closed_form_price_matches_killed_density_quadrature(spot: float) -> None:
    closed_form = black_scholes_up_and_out_call(
        spot=spot,
        strike=100.0,
        barrier=120.0,
        time_to_maturity=0.25,
        r=0.0,
        q=0.0,
        sigma=0.2,
    )
    quadrature = up_and_out_call_price_quadrature(
        s0=spot,
        strike=100.0,
        barrier=120.0,
        maturity=0.25,
        r=0.0,
        q=0.0,
        sigma=0.2,
    )
    assert float(closed_form.price) == pytest.approx(quadrature, abs=1e-11)


@pytest.mark.parametrize("spot", [90.0, 100.0, 110.0, 118.0])
def test_analytic_barrier_delta_matches_central_difference(spot: float) -> None:
    bump = 1e-3
    value = black_scholes_up_and_out_call(
        spot=spot,
        strike=100.0,
        barrier=120.0,
        time_to_maturity=0.25,
        r=0.01,
        q=0.0,
        sigma=0.2,
    )
    up = black_scholes_up_and_out_call(
        spot=spot + bump,
        strike=100.0,
        barrier=120.0,
        time_to_maturity=0.25,
        r=0.01,
        q=0.0,
        sigma=0.2,
    ).price
    down = black_scholes_up_and_out_call(
        spot=spot - bump,
        strike=100.0,
        barrier=120.0,
        time_to_maturity=0.25,
        r=0.01,
        q=0.0,
        sigma=0.2,
    ).price
    assert float(value.delta) == pytest.approx(float((up - down) / (2.0 * bump)), rel=1e-7)


def test_barrier_price_bounds_and_remote_barrier_limit() -> None:
    vanilla = black_scholes_call_price(
        s0=100.0, strike=100.0, maturity=0.25, r=0.0, q=0.0, sigma=0.2
    )
    barriers = [110.0, 120.0, 150.0, 1000.0]
    prices = [
        float(
            black_scholes_up_and_out_call(
                spot=100.0,
                strike=100.0,
                barrier=barrier,
                time_to_maturity=0.25,
                r=0.0,
                q=0.0,
                sigma=0.2,
            ).price
        )
        for barrier in barriers
    ]
    assert all(0.0 <= price <= vanilla for price in prices)
    assert all(later > earlier for earlier, later in zip(prices, prices[1:], strict=False))
    assert prices[-1] == pytest.approx(vanilla, abs=1e-12)


def test_price_and_delta_are_zero_after_knockout() -> None:
    values = black_scholes_up_and_out_call(
        spot=np.array([119.0, 120.0, 121.0]),
        strike=100.0,
        barrier=120.0,
        time_to_maturity=0.25,
        r=0.0,
        q=0.0,
        sigma=0.2,
    )
    assert values.price[0] > 0.0
    np.testing.assert_array_equal(values.price[1:], 0.0)
    np.testing.assert_array_equal(values.delta[1:], 0.0)
