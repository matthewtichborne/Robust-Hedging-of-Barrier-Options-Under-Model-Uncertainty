"""Projected full-truncation Euler reference for Heston."""

import math

import numpy as np

from robust_hedging.models.heston import (
    HestonDrivers,
    HestonParameters,
    HestonPaths,
    correlated_spot_normal,
    deterministic_variance_step,
    generate_heston_drivers,
    validate_heston_drivers,
)


def simulate_heston_euler(
    parameters: HestonParameters,
    *,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    drivers: HestonDrivers | None = None,
) -> HestonPaths:
    """Simulate Heston with log spot and projected full-truncation variance.

    Drift and diffusion use ``max(v, 0)`` and the stored next variance is projected to
    zero. This robust debugging reference is intentionally not the production scheme.
    """
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    if drivers is not None and seed is not None:
        raise ValueError("provide either seed or drivers, not both")
    active_drivers = drivers or generate_heston_drivers(
        n_paths=n_paths, n_steps=n_steps, seed=0 if seed is None else seed
    )
    validate_heston_drivers(active_drivers, n_paths=n_paths, n_steps=n_steps)

    dt = parameters.maturity / n_steps
    sqrt_dt = math.sqrt(dt)
    times = np.linspace(0.0, parameters.maturity, n_steps + 1, dtype=np.float64)
    spot = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    variance = np.empty_like(spot)
    spot[:, 0] = parameters.s0
    variance[:, 0] = parameters.v0
    spot_normal = correlated_spot_normal(
        active_drivers.variance_normal, active_drivers.spot_independent_normal, parameters.rho
    )

    for step in range(n_steps):
        current_variance = variance[:, step]
        if parameters.xi == 0.0:
            next_variance, integrated_variance = deterministic_variance_step(
                current_variance, parameters, dt
            )
            log_increment = (
                (parameters.r - parameters.q) * dt
                - 0.5 * integrated_variance
                + np.sqrt(integrated_variance) * active_drivers.spot_independent_normal[:, step]
            )
        else:
            truncated = np.maximum(current_variance, 0.0)
            next_variance = np.maximum(
                current_variance
                + parameters.kappa * (parameters.theta - truncated) * dt
                + parameters.xi
                * np.sqrt(truncated)
                * sqrt_dt
                * active_drivers.variance_normal[:, step],
                0.0,
            )
            log_increment = (parameters.r - parameters.q - 0.5 * truncated) * dt + np.sqrt(
                truncated
            ) * sqrt_dt * spot_normal[:, step]
        variance[:, step + 1] = next_variance
        spot[:, step + 1] = spot[:, step] * np.exp(log_increment)
    return HestonPaths(times=times, spot=spot, variance=variance)
