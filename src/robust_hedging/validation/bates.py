"""Frozen Bates generator validation for Phase 4."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robust_hedging.derivatives.vanilla import european_call_payoff
from robust_hedging.models.bates import BatesParameters, simulate_bates
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.pricing.bates_fourier import bates_call_price
from robust_hedging.pricing.heston_fourier import heston_call_price
from robust_hedging.pricing.monte_carlo import monte_carlo_price


@dataclass(frozen=True)
class BatesValidationReport:
    """Distribution, martingale, pricing, and limiting-case diagnostics."""

    n_paths: int
    n_steps: int
    seed: int
    relative_jump_compensator: float
    expected_total_jump_count_mean: float
    empirical_total_jump_count_mean: float
    empirical_total_jump_count_variance: float
    maximum_count_probability_error: float
    expected_total_log_jump_mean: float
    empirical_total_log_jump_mean: float
    expected_total_log_jump_variance: float
    empirical_total_log_jump_variance: float
    martingale_z_score: float
    semi_analytic_price: float
    monte_carlo_price: float
    monte_carlo_standard_error: float
    zero_intensity_max_spot_difference: float
    zero_intensity_max_variance_difference: float
    zero_intensity_price_difference: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_bates(
    parameters: BatesParameters,
    *,
    strike: float,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> BatesValidationReport:
    """Validate compensated Bates simulation against theory and Fourier pricing."""
    if n_paths < 2 or n_steps <= 0:
        raise ValueError("n_paths must be at least two and n_steps positive")
    paths = simulate_bates(parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    total_count = np.sum(paths.jump_count, axis=1)
    total_log_jump = np.sum(paths.log_jump, axis=1)
    expected_count = parameters.jump_intensity * parameters.heston.maturity
    count_probabilities = np.array(
        [
            math.exp(-expected_count),
            expected_count * math.exp(-expected_count),
            1.0 - math.exp(-expected_count) * (1.0 + expected_count),
        ]
    )
    empirical_probabilities = np.array(
        [np.mean(total_count == 0), np.mean(total_count == 1), np.mean(total_count >= 2)]
    )
    expected_log_mean = expected_count * parameters.mean_log_jump
    expected_log_variance = expected_count * (
        parameters.jump_volatility**2 + parameters.mean_log_jump**2
    )

    discounted_spot = (
        math.exp(-parameters.heston.r * parameters.heston.maturity) * paths.spot[:, -1]
    )
    martingale_target = parameters.heston.s0 * math.exp(
        -parameters.heston.q * parameters.heston.maturity
    )
    martingale_se = float(np.std(discounted_spot, ddof=1) / math.sqrt(n_paths))
    martingale_z = (float(np.mean(discounted_spot)) - martingale_target) / martingale_se
    reference_price = bates_call_price(parameters, strike=strike)
    estimate = monte_carlo_price(
        european_call_payoff(paths.spot[:, -1], strike),
        maturity=parameters.heston.maturity,
        rate=parameters.heston.r,
    )

    zero = BatesParameters(
        heston=parameters.heston,
        jump_intensity=0.0,
        mean_log_jump=parameters.mean_log_jump,
        jump_volatility=parameters.jump_volatility,
    )
    zero_paths = simulate_bates(zero, n_paths=n_paths, n_steps=n_steps, seed=seed)
    heston_paths = simulate_heston_qe(
        parameters.heston, n_paths=n_paths, n_steps=n_steps, seed=seed
    )
    zero_spot_difference = float(np.max(np.abs(zero_paths.spot - heston_paths.spot)))
    zero_variance_difference = float(np.max(np.abs(zero_paths.variance - heston_paths.variance)))
    zero_price_difference = abs(
        bates_call_price(zero, strike=strike) - heston_call_price(parameters.heston, strike=strike)
    )

    count_mean_se = math.sqrt(expected_count / n_paths)
    log_mean_se = math.sqrt(expected_log_variance / n_paths)
    empirical_count_variance = float(np.var(total_count, ddof=1))
    empirical_log_variance = float(np.var(total_log_jump, ddof=1))
    passed = (
        abs(float(np.mean(total_count)) - expected_count) <= 4.0 * count_mean_se
        and abs(empirical_count_variance / expected_count - 1.0) <= 0.04
        and float(np.max(np.abs(empirical_probabilities - count_probabilities))) <= 0.005
        and abs(float(np.mean(total_log_jump)) - expected_log_mean) <= 4.0 * log_mean_se
        and abs(empirical_log_variance / expected_log_variance - 1.0) <= 0.06
        and abs(martingale_z) <= 4.0
        and abs(estimate.estimate - reference_price) <= 4.0 * estimate.standard_error
        and zero_spot_difference == 0.0
        and zero_variance_difference == 0.0
        and zero_price_difference <= 1e-10
    )
    return BatesValidationReport(
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
        relative_jump_compensator=parameters.relative_jump_compensator,
        expected_total_jump_count_mean=expected_count,
        empirical_total_jump_count_mean=float(np.mean(total_count)),
        empirical_total_jump_count_variance=empirical_count_variance,
        maximum_count_probability_error=float(
            np.max(np.abs(empirical_probabilities - count_probabilities))
        ),
        expected_total_log_jump_mean=expected_log_mean,
        empirical_total_log_jump_mean=float(np.mean(total_log_jump)),
        expected_total_log_jump_variance=expected_log_variance,
        empirical_total_log_jump_variance=empirical_log_variance,
        martingale_z_score=martingale_z,
        semi_analytic_price=reference_price,
        monte_carlo_price=estimate.estimate,
        monte_carlo_standard_error=estimate.standard_error,
        zero_intensity_max_spot_difference=zero_spot_difference,
        zero_intensity_max_variance_difference=zero_variance_difference,
        zero_intensity_price_difference=zero_price_difference,
        passed=passed,
    )
