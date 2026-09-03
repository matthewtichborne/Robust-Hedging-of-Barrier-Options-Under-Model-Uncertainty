"""Transparent two-state, jump-free regime-switching volatility model."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from robust_hedging.models.heston import FloatArray, HestonPaths


@dataclass(frozen=True)
class RegimeStateParameters:
    """Variance parameters active during one Markov regime."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self) -> None:
        values = (self.v0, self.kappa, self.theta, self.xi, self.rho)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("regime parameters must be finite")
        if self.v0 < 0.0 or self.theta < 0.0 or self.xi < 0.0:
            raise ValueError("v0, theta, and xi must be non-negative")
        if self.kappa <= 0.0 or not -1.0 <= self.rho <= 1.0:
            raise ValueError("kappa must be positive and rho in [-1, 1]")


@dataclass(frozen=True)
class RegimeSwitchingParameters:
    """Two-state Markov regime specification with per-step transition probabilities."""

    s0: float
    r: float
    q: float
    maturity: float
    low: RegimeStateParameters
    high: RegimeStateParameters
    transition_matrix: tuple[tuple[float, float], tuple[float, float]]
    initial_high_probability: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.s0, self.r, self.q, self.maturity)):
            raise ValueError("market parameters must be finite")
        if self.s0 <= 0.0 or self.maturity <= 0.0:
            raise ValueError("s0 and maturity must be strictly positive")
        matrix = np.asarray(self.transition_matrix, dtype=np.float64)
        if matrix.shape != (2, 2) or not np.isfinite(matrix).all():
            raise ValueError("transition_matrix must be finite with shape (2, 2)")
        if (matrix < 0.0).any() or (matrix > 1.0).any():
            raise ValueError("transition probabilities must lie in [0, 1]")
        if not np.allclose(matrix.sum(axis=1), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("transition_matrix rows must sum to one")
        if not math.isfinite(self.initial_high_probability) or not (
            0.0 <= self.initial_high_probability <= 1.0
        ):
            raise ValueError("initial_high_probability must lie in [0, 1]")


@dataclass(frozen=True)
class RegimeDrivers:
    """Random inputs for a regime-switching path batch."""

    initial_uniform: FloatArray
    variance_normal: FloatArray
    spot_independent_normal: FloatArray
    transition_uniform: FloatArray


@dataclass(frozen=True)
class RegimeSwitchingPaths(HestonPaths):
    """Heston-like paths plus the evaluation-only latent regime label."""

    regime: npt.NDArray[np.int8]


def generate_regime_drivers(*, n_paths: int, n_steps: int, seed: int) -> RegimeDrivers:
    """Generate reproducible regime, variance, and spot drivers."""
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    rng = np.random.default_rng(seed)
    return RegimeDrivers(
        initial_uniform=rng.random(n_paths, dtype=np.float64),
        variance_normal=rng.standard_normal((n_paths, n_steps), dtype=np.float64),
        spot_independent_normal=rng.standard_normal((n_paths, n_steps), dtype=np.float64),
        transition_uniform=rng.random((n_paths, n_steps), dtype=np.float64),
    )


def simulate_regime_switching(
    parameters: RegimeSwitchingParameters,
    *,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    drivers: RegimeDrivers | None = None,
    transition_matrices: npt.ArrayLike | None = None,
) -> RegimeSwitchingPaths:
    """Simulate state-dependent projected Euler dynamics and Markov transitions.

    The regime stored at date ``i`` controls dynamics over ``[t_i, t_(i+1)]``;
    transition occurs at the end of that interval.
    """
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    if seed is not None and drivers is not None:
        raise ValueError("provide either seed or drivers, not both")
    active = drivers or generate_regime_drivers(
        n_paths=n_paths, n_steps=n_steps, seed=0 if seed is None else seed
    )
    expected = (n_paths, n_steps)
    if active.initial_uniform.shape != (n_paths,):
        raise ValueError(f"initial_uniform must have shape {(n_paths,)}")
    if any(
        array.shape != expected
        for array in (
            active.variance_normal,
            active.spot_independent_normal,
            active.transition_uniform,
        )
    ):
        raise ValueError(f"step drivers must have shape {expected}")
    if not all(
        np.isfinite(array).all()
        for array in (
            active.initial_uniform,
            active.variance_normal,
            active.spot_independent_normal,
            active.transition_uniform,
        )
    ):
        raise ValueError("regime drivers must be finite")
    if (
        (active.initial_uniform < 0.0).any()
        or (active.initial_uniform >= 1.0).any()
        or (active.transition_uniform < 0.0).any()
        or (active.transition_uniform >= 1.0).any()
    ):
        raise ValueError("regime uniforms must lie in [0, 1)")

    dt = parameters.maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    times = np.linspace(0.0, parameters.maturity, n_steps + 1, dtype=np.float64)
    spot = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    variance = np.empty_like(spot)
    regime = np.empty((n_paths, n_steps + 1), dtype=np.int8)
    spot[:, 0] = parameters.s0
    regime[:, 0] = (active.initial_uniform < parameters.initial_high_probability).astype(np.int8)
    variance[:, 0] = np.where(regime[:, 0] == 1, parameters.high.v0, parameters.low.v0)
    matrix = np.asarray(parameters.transition_matrix, dtype=np.float64)
    matrices = None
    if transition_matrices is not None:
        matrices = np.asarray(transition_matrices, dtype=np.float64)
        if matrices.shape != (n_steps, 2, 2) or not np.isfinite(matrices).all():
            raise ValueError(f"transition_matrices must be finite with shape {(n_steps, 2, 2)}")
        if (
            (matrices < 0.0).any()
            or (matrices > 1.0).any()
            or not np.allclose(matrices.sum(axis=2), 1.0, rtol=0.0, atol=1e-12)
        ):
            raise ValueError("each time-dependent transition matrix must be stochastic")

    for step in range(n_steps):
        high = regime[:, step] == 1
        kappa = np.where(high, parameters.high.kappa, parameters.low.kappa)
        theta = np.where(high, parameters.high.theta, parameters.low.theta)
        xi = np.where(high, parameters.high.xi, parameters.low.xi)
        rho = np.where(high, parameters.high.rho, parameters.low.rho)
        current = variance[:, step]
        truncated = np.maximum(current, 0.0)
        next_variance = np.empty(n_paths, dtype=np.float64)
        integrated = np.empty(n_paths, dtype=np.float64)
        deterministic = xi == 0.0
        if np.any(deterministic):
            decay = np.exp(-kappa[deterministic] * dt)
            next_variance[deterministic] = (
                theta[deterministic] + (current[deterministic] - theta[deterministic]) * decay
            )
            integrated[deterministic] = (
                theta[deterministic] * dt
                + (current[deterministic] - theta[deterministic])
                * (1.0 - decay)
                / kappa[deterministic]
            )
        stochastic = ~deterministic
        if np.any(stochastic):
            next_variance[stochastic] = np.maximum(
                current[stochastic]
                + kappa[stochastic] * (theta[stochastic] - truncated[stochastic]) * dt
                + xi[stochastic]
                * np.sqrt(truncated[stochastic])
                * sqrt_dt
                * active.variance_normal[stochastic, step],
                0.0,
            )
            integrated[stochastic] = truncated[stochastic] * dt
        spot_normal = (
            rho * active.variance_normal[:, step]
            + np.sqrt(np.maximum(1.0 - rho**2, 0.0)) * active.spot_independent_normal[:, step]
        )
        spot_normal[deterministic] = active.spot_independent_normal[deterministic, step]
        log_increment = (
            (parameters.r - parameters.q) * dt
            - 0.5 * integrated
            + np.sqrt(np.maximum(integrated, 0.0)) * spot_normal
        )
        variance[:, step + 1] = next_variance
        spot[:, step + 1] = spot[:, step] * np.exp(log_increment)
        active_matrix = matrix if matrices is None else matrices[step]
        probability_high = active_matrix[regime[:, step], 1]
        regime[:, step + 1] = (active.transition_uniform[:, step] < probability_high).astype(
            np.int8
        )
    return RegimeSwitchingPaths(times=times, spot=spot, variance=variance, regime=regime)
