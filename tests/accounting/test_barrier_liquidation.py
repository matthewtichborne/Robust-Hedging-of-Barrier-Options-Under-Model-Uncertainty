import numpy as np
import pytest

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.hedging.accounting import self_financing_pnl
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions


def test_knockout_forces_immediate_liquidation_and_no_later_trade() -> None:
    contract = UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25)
    spot = np.array([[100.0, 121.0, 115.0, 110.0]])
    times = np.linspace(0.0, 0.25, 4)
    hedge = barrier_call_delta_positions(
        spot=spot,
        times=times,
        contract=contract,
        rate=0.0,
        dividend_yield=0.0,
        sigma=0.2,
    )
    assert hedge[0, 0] != 0.0
    np.testing.assert_array_equal(hedge[0, 1:], 0.0)

    result = self_financing_pnl(
        spot=spot,
        times=times,
        target_hedge=hedge,
        initial_premium=0.0,
        payoff=0.0,
        rate=0.0,
        cost_rate=0.001,
    )
    assert result.trade[0, 1] == pytest.approx(-hedge[0, 0])
    np.testing.assert_array_equal(result.trade[0, 2:], 0.0)
    assert result.transaction_cost[0, 1] == pytest.approx(0.001 * 121.0 * abs(hedge[0, 0]))
    np.testing.assert_array_equal(result.transaction_cost[0, 2:], 0.0)


def test_final_date_knockout_still_liquidates_at_maturity() -> None:
    contract = UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25)
    spot = np.array([[100.0, 110.0, 120.0]])
    times = np.array([0.0, 0.125, 0.25])
    hedge = barrier_call_delta_positions(
        spot=spot,
        times=times,
        contract=contract,
        rate=0.0,
        dividend_yield=0.0,
        sigma=0.2,
    )
    result = self_financing_pnl(
        spot=spot,
        times=times,
        target_hedge=hedge,
        initial_premium=0.0,
        payoff=0.0,
        rate=0.0,
        cost_rate=0.001,
    )
    assert result.trade[0, -1] == pytest.approx(-hedge[0, -1])
    assert result.transaction_cost[0, -1] == pytest.approx(0.001 * 120.0 * abs(hedge[0, -1]))
