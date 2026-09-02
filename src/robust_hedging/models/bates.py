"""Drift-compensated Bates jump-stochastic-volatility simulation."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from robust_hedging.models.heston import (
    FloatArray,
    HestonDrivers,
    HestonParameters,
)
from robust_hedging.models.heston_qe import simulate_heston_qe

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class BatesParameters:
    """Heston background plus normally distributed log-jump parameters."""

    heston: HestonParameters
    jump_intensity: float
    mean_log_jump: float
    jump_volatility: float

    def __post_init__(self) -> None:
        values = (self.jump_intensity, self.mean_log_jump, self.jump_volatility)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Bates jump parameters must be finite")
        if self.jump_intensity < 0.0 or self.jump_volatility < 0.0:
            raise ValueError("jump_intensity and jump_volatility must be non-negative")

    @property
    def relative_jump_compensator(self) -> float:
        """Return ``E[J - 1]`` for lognormal multiplier ``J``."""
        return math.exp(self.mean_log_jump + 0.5 * self.jump_volatility**2) - 1.0


@dataclass(frozen=True)
class BatesDrivers:
    """Random inputs sufficient to reproduce one Bates path batch."""

    heston: HestonDrivers
    jump_count: IntArray
    jump_normal: FloatArray


@dataclass(frozen=True)
class BatesPaths:
    """Canonical Bates output with aggregate jump diagnostics."""

    times: FloatArray
    spot: FloatArray
    variance: FloatArray
    jump_count: IntArray
    log_jump: FloatArray


def generate_bates_drivers(
    parameters: BatesParameters, *, n_paths: int, n_steps: int, seed: int
) -> BatesDrivers:
    """Generate Heston drivers first, followed by jump counts and jump normals."""
    rng = np.random.default_rng(seed)
    heston = HestonDrivers(
        variance_normal=rng.standard_normal((n_paths, n_steps), dtype=np.float64),
        spot_independent_normal=rng.standard_normal((n_paths, n_steps), dtype=np.float64),
        variance_uniform=np.clip(
            rng.random((n_paths, n_steps), dtype=np.float64),
            np.finfo(np.float64).tiny,
            np.nextafter(1.0, 0.0),
        ),
    )
    jump_count = rng.poisson(
        parameters.jump_intensity * parameters.heston.maturity / n_steps,
        size=(n_paths, n_steps),
    ).astype(np.int64)
    jump_normal = rng.standard_normal((n_paths, n_steps), dtype=np.float64)
    return BatesDrivers(heston=heston, jump_count=jump_count, jump_normal=jump_normal)


def simulate_bates(
    parameters: BatesParameters,
    *,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    drivers: BatesDrivers | None = None,
) -> BatesPaths:
    """Simulate Bates with QE-M diffusion and exact compound-normal log jumps."""
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    if drivers is not None and seed is not None:
        raise ValueError("provide either seed or drivers, not both")
    active = drivers or generate_bates_drivers(
        parameters, n_paths=n_paths, n_steps=n_steps, seed=0 if seed is None else seed
    )
    expected_shape = (n_paths, n_steps)
    if active.jump_count.shape != expected_shape or active.jump_normal.shape != expected_shape:
        raise ValueError(f"jump drivers must have shape {expected_shape}")
    if not np.issubdtype(active.jump_count.dtype, np.integer) or (active.jump_count < 0).any():
        raise ValueError("jump counts must be non-negative integers")
    if not np.isfinite(active.jump_normal).all():
        raise ValueError("jump normals must be finite")

    log_jump = (
        active.jump_count * parameters.mean_log_jump
        + np.sqrt(active.jump_count) * parameters.jump_volatility * active.jump_normal
    )
    dt = parameters.heston.maturity / n_steps
    compensated_adjustment = (
        log_jump - parameters.jump_intensity * parameters.relative_jump_compensator * dt
    )
    heston_paths = simulate_heston_qe(
        parameters.heston,
        n_paths=n_paths,
        n_steps=n_steps,
        drivers=active.heston,
        log_return_adjustments=compensated_adjustment,
    )
    return BatesPaths(
        times=heston_paths.times,
        spot=heston_paths.spot,
        variance=heston_paths.variance,
        jump_count=active.jump_count,
        log_jump=np.asarray(log_jump, dtype=np.float64),
    )
