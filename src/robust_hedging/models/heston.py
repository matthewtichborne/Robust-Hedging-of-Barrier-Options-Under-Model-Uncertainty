"""Shared Heston parameters, outputs, and random-driver utilities."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class HestonParameters:
    """Risk-neutral Heston model parameters."""

    s0: float
    v0: float
    r: float
    q: float
    kappa: float
    theta: float
    xi: float
    rho: float
    maturity: float

    def __post_init__(self) -> None:
        values = (
            self.s0,
            self.v0,
            self.r,
            self.q,
            self.kappa,
            self.theta,
            self.xi,
            self.rho,
            self.maturity,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Heston parameters must be finite")
        if self.s0 <= 0.0 or self.maturity <= 0.0:
            raise ValueError("s0 and maturity must be strictly positive")
        if self.v0 < 0.0 or self.theta < 0.0 or self.xi < 0.0:
            raise ValueError("v0, theta, and xi must be non-negative")
        if self.kappa <= 0.0:
            raise ValueError("kappa must be strictly positive")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1]")

    @property
    def feller_ratio(self) -> float:
        """Return ``2*kappa*theta/xi^2``; infinity in the deterministic limit."""
        return math.inf if self.xi == 0.0 else 2.0 * self.kappa * self.theta / self.xi**2


@dataclass(frozen=True)
class HestonPaths:
    """Canonical Heston path output."""

    times: FloatArray
    spot: FloatArray
    variance: FloatArray


@dataclass(frozen=True)
class HestonDrivers:
    """Independent drivers used by both reference and production schemes."""

    variance_normal: FloatArray
    spot_independent_normal: FloatArray
    variance_uniform: FloatArray


def generate_heston_drivers(*, n_paths: int, n_steps: int, seed: int) -> HestonDrivers:
    """Generate versioned pseudorandom drivers from one NumPy generator."""
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    rng = np.random.default_rng(seed)
    variance_normal = rng.standard_normal((n_paths, n_steps), dtype=np.float64)
    spot_independent_normal = rng.standard_normal((n_paths, n_steps), dtype=np.float64)
    uniforms = rng.random((n_paths, n_steps), dtype=np.float64)
    uniforms = np.clip(uniforms, np.finfo(np.float64).tiny, np.nextafter(1.0, 0.0))
    return HestonDrivers(
        variance_normal=variance_normal,
        spot_independent_normal=spot_independent_normal,
        variance_uniform=uniforms,
    )


def validate_heston_drivers(drivers: HestonDrivers, *, n_paths: int, n_steps: int) -> None:
    """Validate shapes, finiteness, and open-unit-interval uniforms."""
    expected = (n_paths, n_steps)
    if drivers.variance_normal.shape != expected:
        raise ValueError(f"variance_normal must have shape {expected}")
    if drivers.spot_independent_normal.shape != expected:
        raise ValueError(f"spot_independent_normal must have shape {expected}")
    if drivers.variance_uniform.shape != expected:
        raise ValueError(f"variance_uniform must have shape {expected}")
    arrays = (drivers.variance_normal, drivers.spot_independent_normal, drivers.variance_uniform)
    if not all(np.isfinite(array).all() for array in arrays):
        raise ValueError("Heston drivers must be finite")
    if (drivers.variance_uniform <= 0.0).any() or (drivers.variance_uniform >= 1.0).any():
        raise ValueError("variance_uniform must lie strictly inside (0, 1)")


def correlated_spot_normal(
    variance_normal: npt.ArrayLike, independent_normal: npt.ArrayLike, rho: float
) -> FloatArray:
    """Construct the spot Brownian normal with target correlation to variance."""
    if not math.isfinite(rho) or not -1.0 <= rho <= 1.0:
        raise ValueError("rho must lie in [-1, 1]")
    variance = np.asarray(variance_normal, dtype=np.float64)
    independent = np.asarray(independent_normal, dtype=np.float64)
    if (
        variance.shape != independent.shape
        or not np.isfinite(variance).all()
        or not np.isfinite(independent).all()
    ):
        raise ValueError("normal drivers must be finite and have matching shapes")
    return rho * variance + math.sqrt(max(1.0 - rho**2, 0.0)) * independent


def deterministic_variance_step(
    variance: FloatArray, parameters: HestonParameters, dt: float
) -> tuple[FloatArray, FloatArray]:
    """Return exact next variance and integrated variance when ``xi = 0``."""
    decay = math.exp(-parameters.kappa * dt)
    next_variance = parameters.theta + (variance - parameters.theta) * decay
    integrated = (
        parameters.theta * dt + (variance - parameters.theta) * (1.0 - decay) / parameters.kappa
    )
    return next_variance, np.maximum(integrated, 0.0)
