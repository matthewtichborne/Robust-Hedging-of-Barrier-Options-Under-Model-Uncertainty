"""Path construction for committed final-manifest parameter records."""

import math
from typing import Any

import numpy as np

from robust_hedging.evaluation.final_manifest import FinalStressEnvironment
from robust_hedging.models.bates import BatesParameters, simulate_bates
from robust_hedging.models.heston import HestonParameters, HestonPaths
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.models.regime_switching import (
    RegimeStateParameters,
    RegimeSwitchingParameters,
    simulate_regime_switching,
)


def _heston(parameters: dict[str, Any]) -> HestonParameters:
    return HestonParameters(
        100.0,
        float(parameters["v0"]),
        0.0,
        0.0,
        float(parameters["kappa"]),
        float(parameters["theta"]),
        float(parameters["xi"]),
        float(parameters["rho"]),
        0.25,
    )


def _regime_state(parameters: dict[str, Any]) -> RegimeStateParameters:
    return RegimeStateParameters(
        float(parameters["v0"]),
        float(parameters["kappa"]),
        float(parameters["theta"]),
        float(parameters["xi"]),
        float(parameters["rho"]),
    )


def final_environment_paths(
    environment: FinalStressEnvironment, *, n_paths: int, n_steps: int, seed: int
) -> HestonPaths:
    """Simulate one committed environment on one committed path population."""
    parameters = environment.parameters
    if environment.family == "heston":
        return simulate_heston_qe(_heston(parameters), n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment.family == "bates":
        bates_paths = simulate_bates(
            BatesParameters(
                _heston(parameters["heston"]),
                float(parameters["jump_intensity"]),
                float(parameters["mean_log_jump"]),
                float(parameters["jump_volatility"]),
            ),
            n_paths=n_paths,
            n_steps=n_steps,
            seed=seed,
        )
        return HestonPaths(bates_paths.times, bates_paths.spot, bates_paths.variance)
    if environment.family != "regime":
        raise ValueError(f"unknown final environment family: {environment.family}")
    rule = parameters["transition_rule"]
    dt = 0.25 / n_steps
    matrices: np.ndarray | None = None
    if rule == "continuous_time_intensities":
        low_high = float(parameters["low_to_high_intensity_per_year"])
        high_low = float(parameters["high_to_low_intensity_per_year"])
        total = low_high + high_low
        transition_mass = 1.0 - math.exp(-total * dt)
        p01 = low_high / total * transition_mass
        p10 = high_low / total * transition_mass
        matrix = ((1.0 - p01, p01), (p10, 1.0 - p10))
    elif rule == "forced_low_to_high_at_fraction":
        matrix = ((1.0, 0.0), (0.0, 1.0))
        matrices = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], n_steps, axis=0)
        trigger = max(0, math.ceil(float(parameters["transition_time_fraction"]) * n_steps) - 1)
        matrices[trigger] = np.array(((0.0, 1.0), (0.0, 1.0)), dtype=np.float64)
    else:
        raise ValueError(f"unknown regime transition rule: {rule}")
    regime_parameters = RegimeSwitchingParameters(
        s0=100.0,
        r=0.0,
        q=0.0,
        maturity=0.25,
        low=_regime_state(parameters["low"]),
        high=_regime_state(parameters["high"]),
        transition_matrix=matrix,
        initial_high_probability=float(parameters["initial_high_probability"]),
    )
    regime_paths = simulate_regime_switching(
        regime_parameters,
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
        transition_matrices=matrices,
    )
    return HestonPaths(regime_paths.times, regime_paths.spot, regime_paths.variance)
