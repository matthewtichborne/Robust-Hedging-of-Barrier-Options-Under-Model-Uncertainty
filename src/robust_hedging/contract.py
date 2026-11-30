"""Discretely monitored up-and-out call and pathwise payoff."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class UpAndOutCall:
    """Zero-rebate, discretely monitored up-and-out European call."""

    strike: float
    barrier: float
    maturity: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.strike, self.barrier, self.maturity)):
            raise ValueError("contract parameters must be finite")
        if self.strike <= 0.0 or self.maturity <= 0.0:
            raise ValueError("strike and maturity must be strictly positive")
        if self.barrier <= self.strike:
            raise ValueError("the up-and-out call requires barrier > strike")


def barrier_alive(spot: npt.ArrayLike, *, barrier: float) -> npt.NDArray[np.bool_]:
    """Return pathwise survival state at every supplied monitoring date.

    Monitoring includes the initial and final dates. Equality knocks out, and the
    cumulative state prevents revival after a hit.
    """
    if not math.isfinite(barrier) or barrier <= 0.0:
        raise ValueError("barrier must be finite and strictly positive")
    spot_array = np.asarray(spot, dtype=np.float64)
    if spot_array.ndim != 2 or spot_array.shape[1] < 2:
        raise ValueError("spot must have shape (paths, dates), with at least two dates")
    if not np.isfinite(spot_array).all() or (spot_array <= 0.0).any():
        raise ValueError("spot must be finite and strictly positive")
    return np.logical_and.accumulate(spot_array < barrier, axis=1)


def up_and_out_call_payoff(spot: npt.ArrayLike, contract: UpAndOutCall) -> npt.NDArray[np.float64]:
    """Return the terminal payoff under discrete monitoring at every path date."""
    spot_array = np.asarray(spot, dtype=np.float64)
    alive = barrier_alive(spot_array, barrier=contract.barrier)
    vanilla_payoff = np.maximum(spot_array[:, -1] - contract.strike, 0.0)
    return np.asarray(vanilla_payoff * alive[:, -1], dtype=np.float64)
