"""Discrete up-and-out barrier payoff."""

import numpy as np
import numpy.typing as npt

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive


def up_and_out_call_payoff(spot: npt.ArrayLike, contract: UpAndOutCall) -> npt.NDArray[np.float64]:
    """Return the terminal payoff under discrete monitoring at every path date."""
    spot_array = np.asarray(spot, dtype=np.float64)
    alive = barrier_alive(spot_array, barrier=contract.barrier)
    vanilla_payoff = np.maximum(spot_array[:, -1] - contract.strike, 0.0)
    return vanilla_payoff * alive[:, -1]
