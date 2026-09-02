"""Transparent local minimum-variance barrier hedge."""

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from robust_hedging.derivatives.barrier import up_and_out_call_payoff
from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions

FloatArray = npt.NDArray[np.float64]

FEATURE_NAMES = (
    "intercept",
    "scaled_variance",
    "barrier_delta",
)


@dataclass(frozen=True)
class MinimumVarianceHedge:
    """Per-date ridge coefficients for a locally variance-minimising hedge."""

    hedge_coefficients: FloatArray
    ridge_alpha: float
    contract: UpAndOutCall
    rate: float
    dividend_yield: float
    reference_sigma: float
    variance_scale: float
    position_lower: float
    position_upper: float


def minimum_variance_state_features(
    *,
    spot: npt.ArrayLike,
    variance: npt.ArrayLike,
    barrier_delta: npt.ArrayLike,
    strike: float,
    variance_scale: float,
) -> FloatArray:
    """Build dimensionless current-state features without future path information."""
    spot_array = np.asarray(spot, dtype=np.float64)
    variance_array = np.asarray(variance, dtype=np.float64)
    delta_array = np.asarray(barrier_delta, dtype=np.float64)
    if spot_array.shape != variance_array.shape or spot_array.shape != delta_array.shape:
        raise ValueError("spot, variance, and barrier_delta must have matching shapes")
    if not all(np.isfinite(array).all() for array in (spot_array, variance_array, delta_array)):
        raise ValueError("state inputs must be finite")
    if (spot_array <= 0.0).any() or (variance_array < 0.0).any():
        raise ValueError("spot must be positive and variance non-negative")
    if not math.isfinite(strike) or strike <= 0.0:
        raise ValueError("strike must be finite and positive")
    if not math.isfinite(variance_scale) or variance_scale <= 0.0:
        raise ValueError("variance_scale must be finite and positive")

    scaled_variance = variance_array / variance_scale - 1.0
    return np.stack(
        (
            np.ones_like(spot_array),
            scaled_variance,
            delta_array,
        ),
        axis=-1,
    )


def _validate_training_arrays(
    spot: npt.ArrayLike, variance: npt.ArrayLike, times: npt.ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    spot_array = np.asarray(spot, dtype=np.float64)
    variance_array = np.asarray(variance, dtype=np.float64)
    times_array = np.asarray(times, dtype=np.float64)
    if spot_array.ndim != 2 or spot_array.shape[1] < 2:
        raise ValueError("spot must have shape (paths, steps + 1)")
    if variance_array.shape != spot_array.shape:
        raise ValueError("variance must match spot shape")
    if times_array.shape != (spot_array.shape[1],):
        raise ValueError("times must match the path date dimension")
    if not all(np.isfinite(array).all() for array in (spot_array, variance_array, times_array)):
        raise ValueError("training arrays must be finite")
    if (spot_array <= 0.0).any() or (variance_array < 0.0).any():
        raise ValueError("spot must be positive and variance non-negative")
    if times_array[0] != 0.0 or (np.diff(times_array) <= 0.0).any():
        raise ValueError("times must begin at zero and increase strictly")
    return spot_array, variance_array, times_array


def fit_minimum_variance_hedge(
    *,
    spot: npt.ArrayLike,
    variance: npt.ArrayLike,
    times: npt.ArrayLike,
    contract: UpAndOutCall,
    rate: float,
    dividend_yield: float,
    reference_sigma: float,
    variance_scale: float,
    ridge_alpha: float,
    position_bounds: tuple[float, float] = (-2.0, 2.0),
) -> MinimumVarianceHedge:
    """Fit one ridge local-risk regression at each date on training paths only.

    At date ``i``, discounted terminal liability is regressed on current-state basis
    functions and their interactions with the one-step discounted spot increment. The
    interaction coefficients define the state-dependent hedge for that interval.
    """
    spot_array, variance_array, times_array = _validate_training_arrays(spot, variance, times)
    if not np.isclose(times_array[-1], contract.maturity, rtol=0.0, atol=1e-12):
        raise ValueError("final time must equal contract maturity")
    if dividend_yield != 0.0:
        raise ValueError("minimum-variance accounting currently requires zero dividend yield")
    if not math.isfinite(ridge_alpha) or ridge_alpha <= 0.0:
        raise ValueError("ridge_alpha must be finite and strictly positive")
    lower, upper = position_bounds
    if not math.isfinite(lower) or not math.isfinite(upper) or lower >= upper:
        raise ValueError("position bounds must be finite and increasing")

    n_paths, n_dates = spot_array.shape
    if not np.allclose(spot_array[:, 0], spot_array[0, 0], rtol=0.0, atol=1e-12):
        raise ValueError("all training paths must share one initial spot")
    n_steps = n_dates - 1
    alive = barrier_alive(spot_array, barrier=contract.barrier)
    reference_delta = barrier_call_delta_positions(
        spot=spot_array,
        times=times_array,
        contract=contract,
        rate=rate,
        dividend_yield=dividend_yield,
        sigma=reference_sigma,
    )
    discounted_liability = (
        math.exp(-rate * contract.maturity)
        * up_and_out_call_payoff(spot_array, contract)
        / spot_array[0, 0]
    )
    discount = np.exp(-rate * times_array)
    discounted_spot = spot_array * discount[None, :]
    normaliser = spot_array[0, 0]
    coefficients = np.zeros((n_steps, len(FEATURE_NAMES)), dtype=np.float64)

    for step in range(n_steps):
        active = alive[:, step]
        if not np.any(active):
            continue
        features = minimum_variance_state_features(
            spot=spot_array[active, step],
            variance=variance_array[active, step],
            barrier_delta=reference_delta[active, step],
            strike=contract.strike,
            variance_scale=variance_scale,
        )
        increment = (discounted_spot[active, step + 1] - discounted_spot[active, step]) / normaliser
        design = np.concatenate((features, features * increment[:, None]), axis=1)
        gram = design.T @ design / design.shape[0]
        penalty = np.eye(design.shape[1], dtype=np.float64) * ridge_alpha
        penalty[0, 0] = 0.0
        right_hand_side = design.T @ discounted_liability[active] / design.shape[0]
        solution = np.linalg.solve(gram + penalty, right_hand_side)
        coefficients[step] = solution[len(FEATURE_NAMES) :]

    return MinimumVarianceHedge(
        hedge_coefficients=coefficients,
        ridge_alpha=ridge_alpha,
        contract=contract,
        rate=rate,
        dividend_yield=dividend_yield,
        reference_sigma=reference_sigma,
        variance_scale=variance_scale,
        position_lower=lower,
        position_upper=upper,
    )


def minimum_variance_positions(
    hedge: MinimumVarianceHedge,
    *,
    spot: npt.ArrayLike,
    variance: npt.ArrayLike,
    times: npt.ArrayLike,
) -> FloatArray:
    """Evaluate a fitted hedge chronologically on independent paths."""
    spot_array, variance_array, times_array = _validate_training_arrays(spot, variance, times)
    n_paths, n_dates = spot_array.shape
    n_steps = n_dates - 1
    if hedge.hedge_coefficients.shape != (n_steps, len(FEATURE_NAMES)):
        raise ValueError("hedge coefficient shape does not match evaluation grid")
    if not np.isclose(times_array[-1], hedge.contract.maturity, rtol=0.0, atol=1e-12):
        raise ValueError("final time must equal hedge contract maturity")
    alive = barrier_alive(spot_array, barrier=hedge.contract.barrier)
    reference_delta = barrier_call_delta_positions(
        spot=spot_array,
        times=times_array,
        contract=hedge.contract,
        rate=hedge.rate,
        dividend_yield=hedge.dividend_yield,
        sigma=hedge.reference_sigma,
    )
    positions = np.zeros((n_paths, n_steps), dtype=np.float64)
    for step in range(n_steps):
        features = minimum_variance_state_features(
            spot=spot_array[:, step],
            variance=variance_array[:, step],
            barrier_delta=reference_delta[:, step],
            strike=hedge.contract.strike,
            variance_scale=hedge.variance_scale,
        )
        raw = features @ hedge.hedge_coefficients[step]
        positions[:, step] = np.where(
            alive[:, step], np.clip(raw, hedge.position_lower, hedge.position_upper), 0.0
        )
    return positions
