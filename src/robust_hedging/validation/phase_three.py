"""Frozen Heston simulator and pricing validation laboratory for Phase 3."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robust_hedging.derivatives.vanilla import european_call_payoff
from robust_hedging.models.heston import (
    HestonDrivers,
    HestonParameters,
    correlated_spot_normal,
    generate_heston_drivers,
)
from robust_hedging.models.heston_euler import simulate_heston_euler
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.pricing.heston_fourier import heston_call_price
from robust_hedging.pricing.monte_carlo import monte_carlo_price


@dataclass(frozen=True)
class HestonGridResult:
    """Pricing and moment diagnostics at one time-step refinement."""

    steps: int
    qe_price: float
    qe_price_standard_error: float
    qe_price_error: float
    qe_martingale_z_score: float
    qe_terminal_variance_mean: float
    euler_price: float
    euler_price_standard_error: float
    euler_price_error: float
    euler_martingale_z_score: float
    euler_terminal_variance_mean: float
    qe_euler_paired_difference: float
    qe_euler_paired_standard_error: float


@dataclass(frozen=True)
class PhaseThreeValidationReport:
    """Machine-readable Phase 3 validation outputs."""

    n_paths: int
    max_steps: int
    seed: int
    feller_ratio: float
    semi_analytic_price: float
    empirical_brownian_correlation: float
    target_brownian_correlation: float
    theoretical_terminal_variance_mean: float
    grid_results: tuple[HestonGridResult, ...]
    deterministic_limit_price: float
    deterministic_limit_monte_carlo_price: float
    deterministic_limit_price_standard_error: float
    deterministic_limit_max_variance_error: float
    minimum_qe_variance: float
    minimum_euler_variance: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable report data."""
        return asdict(self)


def aggregate_heston_drivers(drivers: HestonDrivers, *, n_steps: int) -> HestonDrivers:
    """Aggregate fine normal drivers and retain one independent uniform per block."""
    n_paths, max_steps = drivers.variance_normal.shape
    if n_steps <= 0 or max_steps % n_steps != 0:
        raise ValueError("n_steps must be a positive divisor of the driver grid")
    block = max_steps // n_steps

    def aggregate(normal: np.ndarray) -> np.ndarray:
        return normal.reshape(n_paths, n_steps, block).sum(axis=2) / math.sqrt(block)

    uniforms = drivers.variance_uniform.reshape(n_paths, n_steps, block)[:, :, -1]
    return HestonDrivers(
        variance_normal=aggregate(drivers.variance_normal),
        spot_independent_normal=aggregate(drivers.spot_independent_normal),
        variance_uniform=uniforms,
    )


def _martingale_z(terminal_spot: np.ndarray, parameters: HestonParameters) -> float:
    discounted = math.exp(-parameters.r * parameters.maturity) * terminal_spot
    target = parameters.s0 * math.exp(-parameters.q * parameters.maturity)
    standard_error = float(np.std(discounted, ddof=1) / math.sqrt(discounted.size))
    return (float(np.mean(discounted)) - target) / standard_error


def validate_phase_three(
    parameters: HestonParameters,
    *,
    strike: float,
    n_paths: int,
    max_steps: int,
    seed: int,
    step_grid: tuple[int, ...] = (21, 63, 252),
) -> PhaseThreeValidationReport:
    """Validate Heston schemes against moments and independent European pricing."""
    if n_paths < 2 or max_steps <= 0:
        raise ValueError("n_paths must be at least two and max_steps must be positive")
    if len(step_grid) < 2 or tuple(sorted(set(step_grid))) != step_grid:
        raise ValueError("step_grid must contain at least two increasing unique grids")
    if any(max_steps % steps != 0 for steps in step_grid):
        raise ValueError("every step grid must divide max_steps")

    reference_price = heston_call_price(parameters, strike=strike)
    theoretical_variance_mean = parameters.theta + (parameters.v0 - parameters.theta) * math.exp(
        -parameters.kappa * parameters.maturity
    )
    fine_drivers = generate_heston_drivers(n_paths=n_paths, n_steps=max_steps, seed=seed)
    correlated = correlated_spot_normal(
        fine_drivers.variance_normal, fine_drivers.spot_independent_normal, parameters.rho
    )
    empirical_correlation = float(
        np.corrcoef(fine_drivers.variance_normal.ravel(), correlated.ravel())[0, 1]
    )

    grid_results: list[HestonGridResult] = []
    minimum_qe_variance = math.inf
    minimum_euler_variance = math.inf
    finest_qe_variance: np.ndarray | None = None
    finest_euler_variance: np.ndarray | None = None
    for steps in step_grid:
        drivers = aggregate_heston_drivers(fine_drivers, n_steps=steps)
        qe = simulate_heston_qe(parameters, n_paths=n_paths, n_steps=steps, drivers=drivers)
        euler = simulate_heston_euler(parameters, n_paths=n_paths, n_steps=steps, drivers=drivers)
        minimum_qe_variance = min(minimum_qe_variance, float(np.min(qe.variance)))
        minimum_euler_variance = min(minimum_euler_variance, float(np.min(euler.variance)))
        qe_discounted_payoff = math.exp(-parameters.r * parameters.maturity) * (
            european_call_payoff(qe.spot[:, -1], strike)
        )
        euler_discounted_payoff = math.exp(-parameters.r * parameters.maturity) * (
            european_call_payoff(euler.spot[:, -1], strike)
        )
        qe_estimate = monte_carlo_price(
            european_call_payoff(qe.spot[:, -1], strike),
            maturity=parameters.maturity,
            rate=parameters.r,
        )
        euler_estimate = monte_carlo_price(
            european_call_payoff(euler.spot[:, -1], strike),
            maturity=parameters.maturity,
            rate=parameters.r,
        )
        paired_difference = qe_discounted_payoff - euler_discounted_payoff
        grid_results.append(
            HestonGridResult(
                steps=steps,
                qe_price=qe_estimate.estimate,
                qe_price_standard_error=qe_estimate.standard_error,
                qe_price_error=qe_estimate.estimate - reference_price,
                qe_martingale_z_score=_martingale_z(qe.spot[:, -1], parameters),
                qe_terminal_variance_mean=float(np.mean(qe.variance[:, -1])),
                euler_price=euler_estimate.estimate,
                euler_price_standard_error=euler_estimate.standard_error,
                euler_price_error=euler_estimate.estimate - reference_price,
                euler_martingale_z_score=_martingale_z(euler.spot[:, -1], parameters),
                euler_terminal_variance_mean=float(np.mean(euler.variance[:, -1])),
                qe_euler_paired_difference=float(np.mean(paired_difference)),
                qe_euler_paired_standard_error=float(
                    np.std(paired_difference, ddof=1) / math.sqrt(n_paths)
                ),
            )
        )
        if steps == step_grid[-1]:
            finest_qe_variance = qe.variance[:, -1]
            finest_euler_variance = euler.variance[:, -1]

    assert finest_qe_variance is not None
    assert finest_euler_variance is not None
    qe_variance_se = float(np.std(finest_qe_variance, ddof=1) / math.sqrt(n_paths))
    euler_variance_se = float(np.std(finest_euler_variance, ddof=1) / math.sqrt(n_paths))

    deterministic = HestonParameters(
        s0=parameters.s0,
        v0=parameters.v0,
        r=parameters.r,
        q=parameters.q,
        kappa=parameters.kappa,
        theta=parameters.theta,
        xi=0.0,
        rho=parameters.rho,
        maturity=parameters.maturity,
    )
    deterministic_drivers = aggregate_heston_drivers(fine_drivers, n_steps=step_grid[1])
    deterministic_paths = simulate_heston_qe(
        deterministic,
        n_paths=n_paths,
        n_steps=step_grid[1],
        drivers=deterministic_drivers,
    )
    deterministic_price = heston_call_price(deterministic, strike=strike)
    deterministic_estimate = monte_carlo_price(
        european_call_payoff(deterministic_paths.spot[:, -1], strike),
        maturity=parameters.maturity,
        rate=parameters.r,
    )
    expected_variance_path = parameters.theta + (parameters.v0 - parameters.theta) * np.exp(
        -parameters.kappa * deterministic_paths.times
    )
    deterministic_variance_error = float(
        np.max(np.abs(deterministic_paths.variance - expected_variance_path[None, :]))
    )

    finest = grid_results[-1]
    price_checks = (
        abs(finest.qe_price_error) <= 4.0 * finest.qe_price_standard_error
        and abs(finest.euler_price_error) <= 4.0 * finest.euler_price_standard_error
    )
    martingale_checks = (
        abs(finest.qe_martingale_z_score) <= 4.0 and abs(finest.euler_martingale_z_score) <= 4.0
    )
    variance_checks = (
        abs(finest.qe_terminal_variance_mean - theoretical_variance_mean) <= 4.0 * qe_variance_se
        and abs(finest.euler_terminal_variance_mean - theoretical_variance_mean)
        <= 4.0 * euler_variance_se
    )
    deterministic_price_check = (
        abs(deterministic_estimate.estimate - deterministic_price)
        <= 4.0 * deterministic_estimate.standard_error
    )
    refinement_checks = (
        abs(grid_results[-1].qe_price_error)
        <= abs(grid_results[0].qe_price_error) + 2.0 * grid_results[0].qe_price_standard_error
        and abs(grid_results[-1].euler_price_error)
        <= abs(grid_results[0].euler_price_error) + 2.0 * grid_results[0].euler_price_standard_error
    )
    paired_scheme_convergence = all(
        abs(later.qe_euler_paired_difference) < abs(earlier.qe_euler_paired_difference)
        for earlier, later in zip(grid_results, grid_results[1:], strict=False)
    ) and abs(grid_results[-1].qe_euler_paired_difference) <= (
        4.0 * grid_results[-1].qe_euler_paired_standard_error
    )
    passed = (
        abs(empirical_correlation - parameters.rho) <= 0.002
        and minimum_qe_variance >= 0.0
        and minimum_euler_variance >= 0.0
        and price_checks
        and martingale_checks
        and variance_checks
        and deterministic_price_check
        and deterministic_variance_error <= 1e-12
        and refinement_checks
        and paired_scheme_convergence
    )
    return PhaseThreeValidationReport(
        n_paths=n_paths,
        max_steps=max_steps,
        seed=seed,
        feller_ratio=parameters.feller_ratio,
        semi_analytic_price=reference_price,
        empirical_brownian_correlation=empirical_correlation,
        target_brownian_correlation=parameters.rho,
        theoretical_terminal_variance_mean=theoretical_variance_mean,
        grid_results=tuple(grid_results),
        deterministic_limit_price=deterministic_price,
        deterministic_limit_monte_carlo_price=deterministic_estimate.estimate,
        deterministic_limit_price_standard_error=deterministic_estimate.standard_error,
        deterministic_limit_max_variance_error=deterministic_variance_error,
        minimum_qe_variance=minimum_qe_variance,
        minimum_euler_variance=minimum_euler_variance,
        passed=passed,
    )
