"""Frozen regime-switching generator validation for Phase 4."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robust_hedging.models.regime_switching import (
    RegimeDrivers,
    RegimeStateParameters,
    RegimeSwitchingParameters,
    simulate_regime_switching,
)


@dataclass(frozen=True)
class RegimeValidationReport:
    """Transition, occupancy, martingale, and deterministic-fixture diagnostics."""

    n_paths: int
    n_steps: int
    seed: int
    target_transition_matrix: list[list[float]]
    empirical_transition_matrix: list[list[float]]
    maximum_transition_error: float
    expected_final_high_occupancy: float
    empirical_final_high_occupancy: float
    maximum_occupancy_path_error: float
    martingale_z_score: float
    minimum_variance: float
    deterministic_flip_fixture_passed: bool
    parameter_selection_fixture_passed: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_regime_switching(
    parameters: RegimeSwitchingParameters,
    *,
    n_paths: int,
    n_steps: int,
    seed: int,
) -> RegimeValidationReport:
    """Validate Markov transitions, state selection, and jump-free spot dynamics."""
    if n_paths < 2 or n_steps <= 0:
        raise ValueError("n_paths must be at least two and n_steps positive")
    paths = simulate_regime_switching(parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    matrix = np.asarray(parameters.transition_matrix, dtype=np.float64)
    empirical = np.empty((2, 2), dtype=np.float64)
    for origin in (0, 1):
        origin_mask = paths.regime[:, :-1] == origin
        for destination in (0, 1):
            empirical[origin, destination] = np.mean(
                paths.regime[:, 1:][origin_mask] == destination
            )

    expected_occupancy = np.empty(n_steps + 1, dtype=np.float64)
    expected_occupancy[0] = parameters.initial_high_probability
    distribution = np.array(
        [1.0 - parameters.initial_high_probability, parameters.initial_high_probability]
    )
    for step in range(n_steps):
        distribution = distribution @ matrix
        expected_occupancy[step + 1] = distribution[1]
    empirical_occupancy = np.mean(paths.regime, axis=0)

    discounted_spot = math.exp(-parameters.r * parameters.maturity) * paths.spot[:, -1]
    target = parameters.s0 * math.exp(-parameters.q * parameters.maturity)
    martingale_se = float(np.std(discounted_spot, ddof=1) / math.sqrt(n_paths))
    martingale_z = (float(np.mean(discounted_spot)) - target) / martingale_se

    low = RegimeStateParameters(v0=0.01, kappa=1.0, theta=0.01, xi=0.0, rho=0.0)
    high = RegimeStateParameters(v0=0.09, kappa=2.0, theta=0.16, xi=0.0, rho=0.0)
    fixture_parameters = RegimeSwitchingParameters(
        s0=100.0,
        r=0.0,
        q=0.0,
        maturity=1.0,
        low=low,
        high=high,
        transition_matrix=((0.0, 1.0), (1.0, 0.0)),
        initial_high_probability=0.5,
    )
    fixture_drivers = RegimeDrivers(
        initial_uniform=np.array([0.9, 0.1]),
        variance_normal=np.zeros((2, 4)),
        spot_independent_normal=np.zeros((2, 4)),
        transition_uniform=np.full((2, 4), 0.5),
    )
    fixture = simulate_regime_switching(
        fixture_parameters, n_paths=2, n_steps=4, drivers=fixture_drivers
    )
    expected_regimes = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 0, 1]], dtype=np.int8)
    flip_passed = bool(np.array_equal(fixture.regime, expected_regimes))
    dt = 0.25
    expected_low_next = low.theta + (low.v0 - low.theta) * math.exp(-low.kappa * dt)
    expected_high_next = high.theta + (high.v0 - high.theta) * math.exp(-high.kappa * dt)
    selection_passed = bool(
        np.allclose(fixture.variance[:, 1], [expected_low_next, expected_high_next], atol=1e-15)
    )

    transition_error = float(np.max(np.abs(empirical - matrix)))
    occupancy_error = float(np.max(np.abs(empirical_occupancy - expected_occupancy)))
    passed = (
        transition_error <= 0.003
        and occupancy_error <= 0.01
        and abs(martingale_z) <= 4.0
        and float(np.min(paths.variance)) >= 0.0
        and flip_passed
        and selection_passed
    )
    return RegimeValidationReport(
        n_paths=n_paths,
        n_steps=n_steps,
        seed=seed,
        target_transition_matrix=matrix.tolist(),
        empirical_transition_matrix=empirical.tolist(),
        maximum_transition_error=transition_error,
        expected_final_high_occupancy=float(expected_occupancy[-1]),
        empirical_final_high_occupancy=float(empirical_occupancy[-1]),
        maximum_occupancy_path_error=occupancy_error,
        martingale_z_score=martingale_z,
        minimum_variance=float(np.min(paths.variance)),
        deterministic_flip_fixture_passed=flip_passed,
        parameter_selection_fixture_passed=selection_passed,
        passed=passed,
    )
