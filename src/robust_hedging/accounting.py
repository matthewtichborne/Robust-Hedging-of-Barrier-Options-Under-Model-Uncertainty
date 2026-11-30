"""Explicit self-financing stock/cash recursion for a short option."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def proportional_transaction_cost(
    spot: npt.ArrayLike, trade: npt.ArrayLike, cost_rate: float
) -> npt.NDArray[np.float64]:
    """Return one-way cost ``cost_rate * spot * abs(trade)``."""
    if not np.isfinite(cost_rate) or cost_rate < 0.0:
        raise ValueError("cost_rate must be finite and non-negative")
    spot_array = np.asarray(spot, dtype=np.float64)
    trade_array = np.asarray(trade, dtype=np.float64)
    if not np.isfinite(spot_array).all() or (spot_array <= 0.0).any():
        raise ValueError("spot must be finite and strictly positive")
    if not np.isfinite(trade_array).all():
        raise ValueError("trade must be finite")
    return np.asarray(cost_rate * spot_array * np.abs(trade_array), dtype=np.float64)


@dataclass(frozen=True)
class HedgingResult:
    """Terminal result and an auditable ledger for every simulated path."""

    terminal_pnl: FloatArray
    loss: FloatArray
    cumulative_trading_gains: FloatArray
    cumulative_cash_interest: FloatArray
    cumulative_transaction_costs: FloatArray
    cash_after_trade: FloatArray
    trade: FloatArray
    transaction_cost: FloatArray


def _path_vector(value: float | npt.ArrayLike, n_paths: int, name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(n_paths, float(array), dtype=np.float64)
    if array.shape != (n_paths,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite and scalar or shape ({n_paths},)")
    return array


def self_financing_pnl(
    *,
    spot: npt.ArrayLike,
    times: npt.ArrayLike,
    target_hedge: npt.ArrayLike,
    initial_premium: float | npt.ArrayLike,
    payoff: float | npt.ArrayLike,
    rate: float,
    cost_rate: float,
) -> HedgingResult:
    """Run the self-financing recursion for a short option.

    ``target_hedge[:, i]`` is held on ``[t_i, t_(i+1)]``. The initial
    establishment, each intermediate rebalance, and final liquidation are all
    explicit trades and all attract the same proportional one-way cost.
    """
    spot_array = np.asarray(spot, dtype=np.float64)
    times_array = np.asarray(times, dtype=np.float64)
    hedge_array = np.asarray(target_hedge, dtype=np.float64)

    if spot_array.ndim != 2 or spot_array.shape[1] < 2:
        raise ValueError("spot must have shape (paths, steps + 1), with steps >= 1")
    n_paths, n_dates = spot_array.shape
    n_steps = n_dates - 1
    if times_array.shape != (n_dates,):
        raise ValueError(f"times must have shape ({n_dates},)")
    if hedge_array.shape != (n_paths, n_steps):
        raise ValueError(f"target_hedge must have shape ({n_paths}, {n_steps})")
    if not np.isfinite(spot_array).all() or (spot_array <= 0.0).any():
        raise ValueError("spot must be finite and strictly positive")
    if not np.isfinite(times_array).all() or times_array[0] != 0.0:
        raise ValueError("times must be finite and begin at zero")
    if (np.diff(times_array) <= 0.0).any():
        raise ValueError("times must be strictly increasing")
    if not np.isfinite(hedge_array).all():
        raise ValueError("target_hedge must be finite")
    if not np.isfinite(rate):
        raise ValueError("rate must be finite")

    premium = _path_vector(initial_premium, n_paths, "initial_premium")
    liability = _path_vector(payoff, n_paths, "payoff")

    cash = premium.copy()
    previous_hedge = np.zeros(n_paths, dtype=np.float64)
    trading_gains = np.zeros(n_paths, dtype=np.float64)
    cash_interest = np.zeros(n_paths, dtype=np.float64)
    transaction_costs = np.zeros(n_paths, dtype=np.float64)
    cash_ledger = np.empty((n_paths, n_steps), dtype=np.float64)
    trades = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    costs = np.empty((n_paths, n_steps + 1), dtype=np.float64)

    for step in range(n_steps):
        target = hedge_array[:, step]
        trade = target - previous_hedge
        cost = proportional_transaction_cost(spot_array[:, step], trade, cost_rate)
        cash -= trade * spot_array[:, step] + cost
        cash_ledger[:, step] = cash
        trades[:, step] = trade
        costs[:, step] = cost
        transaction_costs += cost

        growth = np.exp(rate * (times_array[step + 1] - times_array[step]))
        interest = cash * (growth - 1.0)
        cash += interest
        cash_interest += interest
        trading_gains += target * (spot_array[:, step + 1] - spot_array[:, step])
        previous_hedge = target

    liquidation_trade = -previous_hedge
    liquidation_cost = proportional_transaction_cost(
        spot_array[:, -1], liquidation_trade, cost_rate
    )
    cash -= liquidation_trade * spot_array[:, -1] + liquidation_cost
    trades[:, -1] = liquidation_trade
    costs[:, -1] = liquidation_cost
    transaction_costs += liquidation_cost
    terminal_pnl = cash - liability

    collapsed_pnl = premium + trading_gains + cash_interest - transaction_costs - liability
    if not np.allclose(terminal_pnl, collapsed_pnl, rtol=1e-12, atol=1e-12):
        raise RuntimeError("self-financing recursion failed its collapsed-identity check")

    return HedgingResult(
        terminal_pnl=terminal_pnl,
        loss=-terminal_pnl,
        cumulative_trading_gains=trading_gains,
        cumulative_cash_interest=cash_interest,
        cumulative_transaction_costs=transaction_costs,
        cash_after_trade=cash_ledger,
        trade=trades,
        transaction_cost=costs,
    )
