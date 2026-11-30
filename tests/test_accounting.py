import math

import numpy as np
import pytest

from robust_hedging.accounting import proportional_transaction_cost, self_financing_pnl
from robust_hedging.barrier_delta import barrier_call_delta_positions
from robust_hedging.contract import UpAndOutCall


def run_fixture(
    spot: list[float],
    hedge: list[float],
    *,
    premium: float = 0.0,
    payoff: float = 0.0,
    rate: float = 0.0,
    cost_rate: float = 0.0,
):
    return self_financing_pnl(
        spot=np.array([spot]),
        times=np.linspace(0.0, 1.0, len(spot)),
        target_hedge=np.array([hedge]),
        initial_premium=premium,
        payoff=payoff,
        rate=rate,
        cost_rate=cost_rate,
    )


def test_zero_hedge_zero_payoff_preserves_zero_wealth() -> None:
    result = run_fixture([100.0, 110.0], [0.0])
    assert result.terminal_pnl[0] == pytest.approx(0.0)
    assert result.loss[0] == pytest.approx(0.0)


def test_one_buy_and_hold_hedge() -> None:
    result = run_fixture([100.0, 110.0], [1.0])
    assert result.terminal_pnl[0] == pytest.approx(10.0)
    np.testing.assert_allclose(result.trade[0], [1.0, -1.0])


def test_two_rebalances_match_hand_calculation() -> None:
    result = run_fixture([100.0, 110.0, 90.0], [1.0, 0.5])
    assert result.cumulative_trading_gains[0] == pytest.approx(0.0)
    assert result.terminal_pnl[0] == pytest.approx(0.0)
    np.testing.assert_allclose(result.trade[0], [1.0, -0.5, -0.5])


def test_initial_rebalance_and_liquidation_costs_are_all_charged() -> None:
    result = run_fixture([100.0, 110.0, 90.0], [1.0, 0.5], cost_rate=0.01)
    np.testing.assert_allclose(result.transaction_cost[0], [1.0, 0.55, 0.45])
    assert result.cumulative_transaction_costs[0] == pytest.approx(2.0)
    assert result.terminal_pnl[0] == pytest.approx(-2.0)


def test_cash_accrues_continuously_at_configured_rate() -> None:
    result = run_fixture([100.0, 100.0], [0.5], premium=100.0, rate=math.log(1.1))
    assert result.cumulative_cash_interest[0] == pytest.approx(5.0)
    assert result.terminal_pnl[0] == pytest.approx(105.0)


def test_short_option_sign_and_loss_orientation() -> None:
    result = run_fixture([100.0, 100.0], [0.0], premium=7.0, payoff=12.0)
    assert result.terminal_pnl[0] == pytest.approx(-5.0)
    assert result.loss[0] == pytest.approx(5.0)


def test_long_short_symmetry_before_costs() -> None:
    short = run_fixture([100.0, 110.0, 95.0], [0.7, 0.2], premium=8.0, payoff=12.0)
    long = run_fixture([100.0, 110.0, 95.0], [-0.7, -0.2], premium=-8.0, payoff=-12.0)
    assert long.terminal_pnl[0] == pytest.approx(-short.terminal_pnl[0])


def test_no_hedge_strategy_has_no_trades_or_costs() -> None:
    positions = np.zeros((2, 2))
    result = self_financing_pnl(
        spot=np.array([[100.0, 105.0, 110.0], [100.0, 95.0, 90.0]]),
        times=np.array([0.0, 0.5, 1.0]),
        target_hedge=positions,
        initial_premium=3.0,
        payoff=np.array([10.0, 0.0]),
        rate=0.0,
        cost_rate=0.01,
    )
    np.testing.assert_array_equal(result.trade, 0.0)
    np.testing.assert_array_equal(result.transaction_cost, 0.0)
    np.testing.assert_allclose(result.terminal_pnl, [-7.0, 3.0])


def test_ledger_reconciles_to_collapsed_identity() -> None:
    result = run_fixture(
        [100.0, 108.0, 102.0], [0.6, 0.1], premium=9.0, payoff=4.0, rate=0.04, cost_rate=0.002
    )
    collapsed = (
        9.0
        + result.cumulative_trading_gains[0]
        + result.cumulative_cash_interest[0]
        - result.cumulative_transaction_costs[0]
        - 4.0
    )
    assert result.terminal_pnl[0] == pytest.approx(collapsed)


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


def test_proportional_cost_uses_absolute_trade() -> None:
    spot = np.array([100.0, 120.0])
    trade = np.array([0.5, -0.25])
    np.testing.assert_allclose(proportional_transaction_cost(spot, trade, 0.001), [0.05, 0.03])


def test_zero_trade_has_zero_cost() -> None:
    assert proportional_transaction_cost(100.0, 0.0, 0.01) == pytest.approx(0.0)


def test_negative_cost_rate_is_rejected() -> None:
    with pytest.raises(ValueError):
        proportional_transaction_cost(100.0, 1.0, -0.001)
