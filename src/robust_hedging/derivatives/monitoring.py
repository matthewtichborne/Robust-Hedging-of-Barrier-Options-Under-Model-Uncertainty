"""Discrete barrier-monitoring state."""

import math

import numpy as np
import numpy.typing as npt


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
