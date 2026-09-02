"""Transparent Monte Carlo mean and pricing confidence intervals."""

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Sample estimate with a two-sided asymptotic normal confidence interval."""

    estimate: float
    standard_error: float
    confidence_level: float
    confidence_interval_low: float
    confidence_interval_high: float
    sample_size: int


def estimate_mean(samples: npt.ArrayLike, *, confidence_level: float = 0.95) -> MonteCarloEstimate:
    """Estimate a finite sample mean and its asymptotic normal interval."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("samples must be a one-dimensional array with at least two values")
    if not np.isfinite(values).all():
        raise ValueError("samples must be finite")
    if not math.isfinite(confidence_level) or not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")

    estimate = float(np.mean(values))
    standard_error = float(np.std(values, ddof=1) / math.sqrt(values.size))
    quantile = NormalDist().inv_cdf(0.5 + 0.5 * confidence_level)
    half_width = quantile * standard_error
    return MonteCarloEstimate(
        estimate=estimate,
        standard_error=standard_error,
        confidence_level=confidence_level,
        confidence_interval_low=estimate - half_width,
        confidence_interval_high=estimate + half_width,
        sample_size=int(values.size),
    )


def monte_carlo_price(
    payoff: npt.ArrayLike,
    *,
    maturity: float,
    rate: float,
    confidence_level: float = 0.95,
) -> MonteCarloEstimate:
    """Estimate the present value of terminal payoff samples."""
    if not math.isfinite(maturity) or maturity <= 0.0:
        raise ValueError("maturity must be finite and strictly positive")
    if not math.isfinite(rate):
        raise ValueError("rate must be finite")
    payoff_array = np.asarray(payoff, dtype=np.float64)
    if (payoff_array < 0.0).any():
        raise ValueError("payoff samples must be non-negative")
    return estimate_mean(
        math.exp(-rate * maturity) * payoff_array,
        confidence_level=confidence_level,
    )
