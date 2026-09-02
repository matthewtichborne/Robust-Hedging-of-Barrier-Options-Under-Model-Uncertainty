"""Black--Scholes European-call price and analytic Greeks."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr  # type: ignore[import-untyped]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class BlackScholesCallGreeks:
    """Vectorised European-call value and conventional analytic Greeks."""

    price: FloatArray
    delta: FloatArray
    gamma: FloatArray
    vega: FloatArray
    theta: FloatArray
    rho: FloatArray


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


def black_scholes_call_greeks(
    *,
    spot: npt.ArrayLike,
    strike: float,
    time_to_maturity: npt.ArrayLike,
    r: float,
    q: float,
    sigma: float,
) -> BlackScholesCallGreeks:
    """Return vectorised price, delta, gamma, vega, theta, and rho.

    Theta is the conventional calendar-time derivative with maturity fixed. Vega is
    per unit volatility and rho is per unit continuously compounded rate. Positive
    time to maturity and volatility are required because gamma/theta are singular at
    the expiry and zero-volatility boundaries.
    """
    scalar_values = (strike, r, q, sigma)
    if not all(math.isfinite(value) for value in scalar_values):
        raise ValueError("Black--Scholes inputs must be finite")
    if strike <= 0.0 or sigma <= 0.0:
        raise ValueError("strike and sigma must be strictly positive")

    spot_array, tau_array = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(time_to_maturity, dtype=np.float64),
    )
    if not np.isfinite(spot_array).all() or (spot_array <= 0.0).any():
        raise ValueError("spot must be finite and strictly positive")
    if not np.isfinite(tau_array).all() or (tau_array <= 0.0).any():
        raise ValueError("time_to_maturity must be finite and strictly positive")

    sqrt_tau = np.sqrt(tau_array)
    volatility = sigma * sqrt_tau
    d1 = (np.log(spot_array / strike) + (r - q + 0.5 * sigma**2) * tau_array) / volatility
    d2 = d1 - volatility
    normal_density = np.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi)
    spot_discount = np.exp(-q * tau_array)
    strike_discount = np.exp(-r * tau_array)
    cdf_d1 = ndtr(d1)
    cdf_d2 = ndtr(d2)

    price = spot_array * spot_discount * cdf_d1 - strike * strike_discount * cdf_d2
    delta = spot_discount * cdf_d1
    gamma = spot_discount * normal_density / (spot_array * volatility)
    vega = spot_array * spot_discount * normal_density * sqrt_tau
    theta = (
        -spot_array * spot_discount * normal_density * sigma / (2.0 * sqrt_tau)
        + q * spot_array * spot_discount * cdf_d1
        - r * strike * strike_discount * cdf_d2
    )
    rho = strike * tau_array * strike_discount * cdf_d2
    return BlackScholesCallGreeks(
        price=np.asarray(price, dtype=np.float64),
        delta=np.asarray(delta, dtype=np.float64),
        gamma=np.asarray(gamma, dtype=np.float64),
        vega=np.asarray(vega, dtype=np.float64),
        theta=np.asarray(theta, dtype=np.float64),
        rho=np.asarray(rho, dtype=np.float64),
    )
