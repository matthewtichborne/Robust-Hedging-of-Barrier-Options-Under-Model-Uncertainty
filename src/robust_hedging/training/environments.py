"""Bounded Heston training-environment randomisation."""

import math
from dataclasses import dataclass

import numpy as np

from robust_hedging.models.heston import HestonParameters


@dataclass(frozen=True)
class HestonTrainingRanges:
    """Economically interpretable uniform sampling bounds."""

    volatility0: tuple[float, float] = (0.12, 0.35)
    long_run_volatility: tuple[float, float] = (0.12, 0.35)
    kappa: tuple[float, float] = (0.5, 5.0)
    xi: tuple[float, float] = (0.2, 1.0)
    rho: tuple[float, float] = (-0.9, -0.2)

    def __post_init__(self) -> None:
        for name, bounds in self.__dict__.items():
            if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds):
                raise ValueError(f"{name} bounds must contain two finite values")
            if bounds[0] >= bounds[1]:
                raise ValueError(f"{name} lower bound must be below upper bound")


def sample_heston_environments(
    *, n_environments: int, seed: int, ranges: HestonTrainingRanges | None = None
) -> tuple[HestonParameters, ...]:
    """Sample Heston parameters once per environment from frozen uniform bounds."""
    if n_environments <= 0:
        raise ValueError("n_environments must be positive")
    active = ranges or HestonTrainingRanges()
    rng = np.random.default_rng(seed)
    environments: list[HestonParameters] = []
    for _ in range(n_environments):
        volatility0 = rng.uniform(*active.volatility0)
        long_run_volatility = rng.uniform(*active.long_run_volatility)
        environments.append(
            HestonParameters(
                s0=100.0,
                v0=float(volatility0**2),
                r=0.0,
                q=0.0,
                kappa=float(rng.uniform(*active.kappa)),
                theta=float(long_run_volatility**2),
                xi=float(rng.uniform(*active.xi)),
                rho=float(rng.uniform(*active.rho)),
                maturity=0.25,
            )
        )
    return tuple(environments)
