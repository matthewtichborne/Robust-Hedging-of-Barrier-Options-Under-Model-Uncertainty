"""Transparent proportional transaction-cost convention."""

import numpy as np
import numpy.typing as npt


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
    return cost_rate * spot_array * np.abs(trade_array)
