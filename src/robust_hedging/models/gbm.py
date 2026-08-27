"""Independent NumPy reference implementation of exact GBM transitions."""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class GBMParameters:
    """Risk-neutral geometric Brownian motion parameters."""

    s0: float
    r: float
    q: float
    sigma: float
    maturity: float

    def __post_init__(self) -> None:
        if not np.isfinite([self.s0, self.r, self.q, self.sigma, self.maturity]).all():
            raise ValueError("GBM parameters must be finite")
        if self.s0 <= 0.0:
            raise ValueError("s0 must be strictly positive")
        if self.sigma < 0.0:
            raise ValueError("sigma must be non-negative")
        if self.maturity <= 0.0:
            raise ValueError("maturity must be strictly positive")


@dataclass(frozen=True)
class GBMPaths:
    """Canonical Phase 0 GBM simulation output."""

    times: FloatArray
    spot: FloatArray


def simulate_exact_gbm(
    parameters: GBMParameters,
    *,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    standard_normals: npt.ArrayLike | None = None,
) -> GBMPaths:
    """Simulate GBM with exact lognormal steps.

    Supplied standard normals make deterministic fixtures and common-random-number
    experiments explicit. Their required shape is ``(n_paths, n_steps)``.
    """
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    if standard_normals is not None and seed is not None:
        raise ValueError("provide either seed or standard_normals, not both")

    if standard_normals is None:
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_paths, n_steps), dtype=np.float64)
    else:
        z = np.asarray(standard_normals, dtype=np.float64)
        if z.shape != (n_paths, n_steps):
            raise ValueError(
                f"standard_normals must have shape {(n_paths, n_steps)}, got {z.shape}"
            )
        if not np.isfinite(z).all():
            raise ValueError("standard_normals must be finite")

    dt = parameters.maturity / n_steps
    drift = (parameters.r - parameters.q - 0.5 * parameters.sigma**2) * dt
    diffusion = parameters.sigma * np.sqrt(dt) * z
    log_increments = drift + diffusion

    log_paths = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    log_paths[:, 0] = np.log(parameters.s0)
    log_paths[:, 1:] = log_paths[:, [0]] + np.cumsum(log_increments, axis=1)

    times = np.linspace(0.0, parameters.maturity, n_steps + 1, dtype=np.float64)
    return GBMPaths(times=times, spot=np.exp(log_paths))
