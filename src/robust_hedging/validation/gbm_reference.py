"""Small, reproducible GBM and vanilla-call reference experiment."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robust_hedging.derivatives.vanilla import european_call_payoff
from robust_hedging.models.gbm import GBMParameters, simulate_exact_gbm
from robust_hedging.pricing.black_scholes import black_scholes_call_price


@dataclass(frozen=True)
class GBMValidationReport:
    """Machine-readable outputs from the Phase 0 reference experiment."""

    n_paths: int
    n_steps: int
    seed: int
    theoretical_terminal_mean: float
    estimated_terminal_mean: float
    terminal_mean_standard_error: float
    terminal_mean_z_score: float
    theoretical_terminal_variance: float
    estimated_terminal_variance: float
    analytic_call_price: float
    monte_carlo_call_price: float
    call_price_standard_error: float
    call_price_z_score: float
    maximum_standard_errors: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable report data."""
        return asdict(self)


def validate_gbm_reference(
    parameters: GBMParameters,
    *,
    strike: float,
    n_paths: int,
    n_steps: int,
    seed: int,
    maximum_standard_errors: float = 4.0,
) -> GBMValidationReport:
    """Compare exact-GBM Monte Carlo moments and call price with theory."""
    if maximum_standard_errors <= 0.0 or not math.isfinite(maximum_standard_errors):
        raise ValueError("maximum_standard_errors must be finite and positive")

    paths = simulate_exact_gbm(parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    terminal = paths.spot[:, -1]
    theoretical_mean = parameters.s0 * math.exp((parameters.r - parameters.q) * parameters.maturity)
    theoretical_variance = (
        parameters.s0**2
        * math.exp(2.0 * (parameters.r - parameters.q) * parameters.maturity)
        * (math.exp(parameters.sigma**2 * parameters.maturity) - 1.0)
    )
    estimated_mean = float(np.mean(terminal))
    estimated_variance = float(np.var(terminal, ddof=1))
    mean_standard_error = math.sqrt(estimated_variance / n_paths)
    mean_z_score = (
        (estimated_mean - theoretical_mean) / mean_standard_error
        if mean_standard_error > 0.0
        else 0.0
    )

    discounted_payoff = math.exp(-parameters.r * parameters.maturity) * european_call_payoff(
        terminal, strike
    )
    monte_carlo_price = float(np.mean(discounted_payoff))
    call_standard_error = float(np.std(discounted_payoff, ddof=1) / math.sqrt(n_paths))
    analytic_price = black_scholes_call_price(
        s0=parameters.s0,
        strike=strike,
        maturity=parameters.maturity,
        r=parameters.r,
        q=parameters.q,
        sigma=parameters.sigma,
    )
    price_z_score = (
        (monte_carlo_price - analytic_price) / call_standard_error
        if call_standard_error > 0.0
        else 0.0
    )
    variance_relative_error = (
        abs(estimated_variance / theoretical_variance - 1.0)
        if theoretical_variance > 0.0
        else float(estimated_variance != 0.0)
    )
    passed = (
        abs(mean_z_score) <= maximum_standard_errors
        and abs(price_z_score) <= maximum_standard_errors
        and variance_relative_error <= 0.03
    )

    return GBMValidationReport(
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
        theoretical_terminal_mean=theoretical_mean,
        estimated_terminal_mean=estimated_mean,
        terminal_mean_standard_error=mean_standard_error,
        terminal_mean_z_score=mean_z_score,
        theoretical_terminal_variance=theoretical_variance,
        estimated_terminal_variance=estimated_variance,
        analytic_call_price=analytic_price,
        monte_carlo_call_price=monte_carlo_price,
        call_price_standard_error=call_standard_error,
        call_price_z_score=price_z_score,
        maximum_standard_errors=maximum_standard_errors,
        passed=passed,
    )
