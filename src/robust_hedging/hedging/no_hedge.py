"""No-hedge benchmark."""

import numpy as np
import numpy.typing as npt


def no_hedge_positions(n_paths: int, n_steps: int) -> npt.NDArray[np.float64]:
    """Return zero target positions at times t_0 through t_(N-1)."""
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    return np.zeros((n_paths, n_steps), dtype=np.float64)
