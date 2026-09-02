import math

import numpy as np
import pytest

from robust_hedging.pricing.monte_carlo import estimate_mean, monte_carlo_price


def test_mean_estimate_and_confidence_interval_match_manual_values() -> None:
    estimate = estimate_mean(np.array([1.0, 2.0, 3.0, 4.0]), confidence_level=0.95)
    assert estimate.estimate == pytest.approx(2.5)
    assert estimate.standard_error == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0], ddof=1) / 2.0)
    assert estimate.confidence_interval_low < estimate.estimate < estimate.confidence_interval_high
    assert estimate.sample_size == 4


def test_monte_carlo_price_discounts_each_payoff() -> None:
    estimate = monte_carlo_price(
        np.array([0.0, 10.0, 20.0]), maturity=2.0, rate=0.03, confidence_level=0.95
    )
    assert estimate.estimate == pytest.approx(10.0 * math.exp(-0.06))


def test_estimator_rejects_invalid_samples_and_confidence() -> None:
    with pytest.raises(ValueError):
        estimate_mean([1.0])
    with pytest.raises(ValueError):
        estimate_mean([1.0, 2.0], confidence_level=1.0)
    with pytest.raises(ValueError):
        monte_carlo_price([-1.0, 2.0], maturity=1.0, rate=0.0)
