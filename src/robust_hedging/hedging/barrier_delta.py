"""Continuous-monitoring Black--Scholes barrier-delta benchmark."""

import math

import numpy as np
import numpy.typing as npt

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive
from robust_hedging.pricing.barrier_bs import black_scholes_up_and_out_call


def barrier_call_delta_positions(
    *,
    spot: npt.ArrayLike,
    times: npt.ArrayLike,
    contract: UpAndOutCall,
    rate: float,
    dividend_yield: float,
    sigma: float,
) -> npt.NDArray[np.float64]:
    """Return continuous-barrier deltas, forced to zero after discrete knock-out."""
    spot_array = np.asarray(spot, dtype=np.float64)
    times_array = np.asarray(times, dtype=np.float64)
    if spot_array.ndim != 2 or spot_array.shape[1] < 2:
        raise ValueError("spot must have shape (paths, steps + 1)")
    if times_array.shape != (spot_array.shape[1],):
        raise ValueError("times length must match the spot date dimension")
    if not np.isclose(times_array[-1], contract.maturity, rtol=0.0, atol=1e-12):
        raise ValueError("the final simulation time must equal contract maturity")
    if not all(math.isfinite(value) for value in (rate, dividend_yield, sigma)):
        raise ValueError("model inputs must be finite")

    alive = barrier_alive(spot_array, barrier=contract.barrier)
    values = black_scholes_up_and_out_call(
        spot=spot_array[:, :-1],
        strike=contract.strike,
        barrier=contract.barrier,
        time_to_maturity=(contract.maturity - times_array[:-1])[None, :],
        r=rate,
        q=dividend_yield,
        sigma=sigma,
    )
    return np.where(alive[:, :-1], values.delta, 0.0)
