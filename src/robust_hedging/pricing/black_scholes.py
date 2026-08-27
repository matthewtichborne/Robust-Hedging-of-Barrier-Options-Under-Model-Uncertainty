"""Minimal scalar Black--Scholes price reference for Phase 0 validation."""

import math


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def black_scholes_call_price(
    *, s0: float, strike: float, maturity: float, r: float, q: float, sigma: float
) -> float:
    """Return a European call price, including deterministic zero-volatility cases."""
    values = (s0, strike, maturity, r, q, sigma)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Black--Scholes inputs must be finite")
    if s0 <= 0.0 or strike <= 0.0 or maturity <= 0.0 or sigma < 0.0:
        raise ValueError("s0, strike and maturity must be positive; sigma non-negative")

    discounted_spot = s0 * math.exp(-q * maturity)
    discounted_strike = strike * math.exp(-r * maturity)
    if sigma == 0.0:
        return max(discounted_spot - discounted_strike, 0.0)

    volatility = sigma * math.sqrt(maturity)
    d1 = (math.log(s0 / strike) + (r - q + 0.5 * sigma**2) * maturity) / volatility
    d2 = d1 - volatility
    return discounted_spot * _normal_cdf(d1) - discounted_strike * _normal_cdf(d2)
