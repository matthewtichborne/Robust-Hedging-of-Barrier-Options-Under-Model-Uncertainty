"""Continuous-monitoring Black--Scholes up-and-out call reference."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr  # type: ignore[import-untyped]

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class UpAndOutCallValue:
    """Continuous-monitoring up-and-out call value and spot delta."""

    price: FloatArray
    delta: FloatArray


def black_scholes_up_and_out_call(
    *,
    spot: npt.ArrayLike,
    strike: float,
    barrier: float,
    time_to_maturity: npt.ArrayLike,
    r: float,
    q: float,
    sigma: float,
) -> UpAndOutCallValue:
    """Return the zero-rebate continuous up-and-out call price and analytic delta.

    The implemented closed form is for ``barrier > strike``. Values are zero when
    spot is already at or above the barrier.
    """
    scalars = (strike, barrier, r, q, sigma)
    if not all(math.isfinite(value) for value in scalars):
        raise ValueError("barrier Black--Scholes inputs must be finite")
    if strike <= 0.0 or barrier <= strike or sigma <= 0.0:
        raise ValueError("require positive strike and sigma, with barrier > strike")
    spot_array, tau_array = np.broadcast_arrays(
        np.asarray(spot, dtype=np.float64),
        np.asarray(time_to_maturity, dtype=np.float64),
    )
    if not np.isfinite(spot_array).all() or (spot_array <= 0.0).any():
        raise ValueError("spot must be finite and strictly positive")
    if not np.isfinite(tau_array).all() or (tau_array <= 0.0).any():
        raise ValueError("time_to_maturity must be finite and strictly positive")

    safe_spot = np.minimum(spot_array, np.nextafter(barrier, 0.0))
    sqrt_tau = np.sqrt(tau_array)
    volatility = sigma * sqrt_tau
    mu = (r - q - 0.5 * sigma**2) / sigma**2
    x1 = np.log(safe_spot / strike) / volatility + (1.0 + mu) * volatility
    x2 = np.log(safe_spot / barrier) / volatility + (1.0 + mu) * volatility
    y1 = np.log(barrier**2 / (safe_spot * strike)) / volatility + (1.0 + mu) * volatility
    y2 = np.log(barrier / safe_spot) / volatility + (1.0 + mu) * volatility

    normalizer = 1.0 / math.sqrt(2.0 * math.pi)
    phi_x1 = normalizer * np.exp(-0.5 * x1**2)
    phi_x2 = normalizer * np.exp(-0.5 * x2**2)
    phi_y1 = normalizer * np.exp(-0.5 * y1**2)
    phi_y2 = normalizer * np.exp(-0.5 * y2**2)
    phi_y1_minus = normalizer * np.exp(-0.5 * (y1 - volatility) ** 2)
    phi_y2_minus = normalizer * np.exp(-0.5 * (y2 - volatility) ** 2)
    phi_x1_minus = normalizer * np.exp(-0.5 * (x1 - volatility) ** 2)
    phi_x2_minus = normalizer * np.exp(-0.5 * (x2 - volatility) ** 2)

    exponent_asset = 2.0 * (mu + 1.0)
    exponent_strike = 2.0 * mu
    image_asset = np.exp(exponent_asset * np.log(barrier / safe_spot))
    image_strike = np.exp(exponent_strike * np.log(barrier / safe_spot))
    asset_image_cdf = ndtr(y1) - ndtr(y2)
    strike_image_cdf = ndtr(y1 - volatility) - ndtr(y2 - volatility)
    asset_cdf = ndtr(x1) - ndtr(x2)
    strike_cdf = ndtr(x1 - volatility) - ndtr(x2 - volatility)
    asset_term = asset_cdf - image_asset * asset_image_cdf
    strike_term = strike_cdf - image_strike * strike_image_cdf

    asset_term_derivative = (
        (phi_x1 - phi_x2) / (safe_spot * volatility)
        + exponent_asset * image_asset * asset_image_cdf / safe_spot
        + image_asset * (phi_y1 - phi_y2) / (safe_spot * volatility)
    )
    strike_term_derivative = (
        (phi_x1_minus - phi_x2_minus) / (safe_spot * volatility)
        + exponent_strike * image_strike * strike_image_cdf / safe_spot
        + image_strike * (phi_y1_minus - phi_y2_minus) / (safe_spot * volatility)
    )
    asset_discount = np.exp(-q * tau_array)
    strike_discount = np.exp(-r * tau_array)
    price = safe_spot * asset_discount * asset_term - strike * strike_discount * strike_term
    delta = asset_discount * (asset_term + safe_spot * asset_term_derivative) - (
        strike * strike_discount * strike_term_derivative
    )

    alive = spot_array < barrier
    return UpAndOutCallValue(
        price=np.where(alive, np.maximum(price, 0.0), 0.0),
        delta=np.where(alive, delta, 0.0),
    )
