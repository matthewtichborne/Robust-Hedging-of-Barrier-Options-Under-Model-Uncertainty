"""Andersen quadratic-exponential Heston simulation with martingale correction."""

import math

import numpy as np
import numpy.typing as npt

from robust_hedging.models.heston import (
    HestonDrivers,
    HestonParameters,
    HestonPaths,
    deterministic_variance_step,
    generate_heston_drivers,
    validate_heston_drivers,
)


def simulate_heston_qe(
    parameters: HestonParameters,
    *,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    drivers: HestonDrivers | None = None,
    psi_threshold: float = 1.5,
    log_return_adjustments: npt.ArrayLike | None = None,
) -> HestonPaths:
    """Simulate Heston using QE variance transitions and martingale correction.

    Optional finite ``log_return_adjustments`` of shape ``(paths, steps)`` are added
    after the diffusion update. Bates uses this hook for independently compensated
    compound-Poisson increments; ordinary Heston callers leave it unset.
    """
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be strictly positive")
    if not 1.0 <= psi_threshold <= 2.0:
        raise ValueError("psi_threshold must lie in [1, 2]")
    if drivers is not None and seed is not None:
        raise ValueError("provide either seed or drivers, not both")
    active_drivers = drivers or generate_heston_drivers(
        n_paths=n_paths, n_steps=n_steps, seed=0 if seed is None else seed
    )
    validate_heston_drivers(active_drivers, n_paths=n_paths, n_steps=n_steps)
    adjustments: npt.NDArray[np.float64] | None = None
    if log_return_adjustments is not None:
        adjustments = np.asarray(log_return_adjustments, dtype=np.float64)
        if adjustments.shape != (n_paths, n_steps) or not np.isfinite(adjustments).all():
            raise ValueError(
                f"log_return_adjustments must be finite with shape {(n_paths, n_steps)}"
            )

    dt = parameters.maturity / n_steps
    times = np.linspace(0.0, parameters.maturity, n_steps + 1, dtype=np.float64)
    spot = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    variance = np.empty_like(spot)
    spot[:, 0] = parameters.s0
    variance[:, 0] = parameters.v0

    if parameters.xi == 0.0:
        for step in range(n_steps):
            next_variance, integrated_variance = deterministic_variance_step(
                variance[:, step], parameters, dt
            )
            variance[:, step + 1] = next_variance
            log_increment = (
                (parameters.r - parameters.q) * dt
                - 0.5 * integrated_variance
                + np.sqrt(integrated_variance) * active_drivers.spot_independent_normal[:, step]
            )
            if adjustments is not None:
                log_increment += adjustments[:, step]
            spot[:, step + 1] = spot[:, step] * np.exp(log_increment)
        return HestonPaths(times=times, spot=spot, variance=variance)

    decay = math.exp(-parameters.kappa * dt)
    gamma1 = 0.5
    gamma2 = 0.5
    k1 = gamma1 * dt * (parameters.kappa * parameters.rho / parameters.xi - 0.5) - (
        parameters.rho / parameters.xi
    )
    k2 = gamma2 * dt * (parameters.kappa * parameters.rho / parameters.xi - 0.5) + (
        parameters.rho / parameters.xi
    )
    k3 = gamma1 * dt * (1.0 - parameters.rho**2)
    k4 = gamma2 * dt * (1.0 - parameters.rho**2)
    mgf_argument = k2 + 0.5 * k4

    for step in range(n_steps):
        current = variance[:, step]
        conditional_mean = parameters.theta + (current - parameters.theta) * decay
        conditional_variance = current * parameters.xi**2 * decay * (
            1.0 - decay
        ) / parameters.kappa + parameters.theta * parameters.xi**2 * (1.0 - decay) ** 2 / (
            2.0 * parameters.kappa
        )
        degenerate = conditional_mean <= np.finfo(float).tiny
        psi = conditional_variance / np.maximum(conditional_mean**2, np.finfo(float).tiny)
        quadratic = (~degenerate) & (psi <= psi_threshold)
        next_variance = np.empty(n_paths, dtype=np.float64)
        log_mgf = np.empty(n_paths, dtype=np.float64)
        next_variance[degenerate] = 0.0
        log_mgf[degenerate] = 0.0

        if np.any(quadratic):
            psi_q = psi[quadratic]
            two_over_psi = 2.0 / psi_q
            b_squared = two_over_psi - 1.0 + np.sqrt(two_over_psi * (two_over_psi - 1.0))
            a = conditional_mean[quadratic] / (1.0 + b_squared)
            next_variance[quadratic] = (
                a * (np.sqrt(b_squared) + active_drivers.variance_normal[quadratic, step]) ** 2
            )
            denominator = 1.0 - 2.0 * mgf_argument * a
            if np.any(denominator <= 0.0):
                raise FloatingPointError("QE quadratic-branch martingale correction is undefined")
            log_mgf[quadratic] = (
                -0.5 * np.log(denominator) + mgf_argument * a * b_squared / denominator
            )

        exponential = (~degenerate) & (~quadratic)
        if np.any(exponential):
            psi_e = psi[exponential]
            probability_zero = (psi_e - 1.0) / (psi_e + 1.0)
            beta = (1.0 - probability_zero) / conditional_mean[exponential]
            uniforms = active_drivers.variance_uniform[exponential, step]
            positive = uniforms > probability_zero
            values = np.zeros_like(uniforms)
            values[positive] = (
                np.log((1.0 - probability_zero[positive]) / (1.0 - uniforms[positive]))
                / beta[positive]
            )
            next_variance[exponential] = values
            if np.any(beta <= mgf_argument):
                raise FloatingPointError("QE exponential-branch martingale correction is undefined")
            mgf = probability_zero + (1.0 - probability_zero) * beta / (beta - mgf_argument)
            log_mgf[exponential] = np.log(mgf)

        conditional_k0 = -(k1 + 0.5 * k3) * current - log_mgf
        diffusion_variance = np.maximum(k3 * current + k4 * next_variance, 0.0)
        log_increment = (
            (parameters.r - parameters.q) * dt
            + conditional_k0
            + k1 * current
            + k2 * next_variance
            + np.sqrt(diffusion_variance) * active_drivers.spot_independent_normal[:, step]
        )
        if adjustments is not None:
            log_increment += adjustments[:, step]
        variance[:, step + 1] = next_variance
        spot[:, step + 1] = spot[:, step] * np.exp(log_increment)
    return HestonPaths(times=times, spot=spot, variance=variance)
