"""Vanilla derivative payoffs used as control experiments."""

import numpy as np
import numpy.typing as npt


def european_call_payoff(terminal_spot: npt.ArrayLike, strike: float) -> npt.NDArray[np.float64]:
    """Return ``max(S_T - K, 0)`` elementwise."""
    if not np.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be finite and strictly positive")
    spot = np.asarray(terminal_spot, dtype=np.float64)
    if not np.isfinite(spot).all() or (spot < 0.0).any():
        raise ValueError("terminal_spot must be finite and non-negative")
    return np.maximum(spot - strike, 0.0)
