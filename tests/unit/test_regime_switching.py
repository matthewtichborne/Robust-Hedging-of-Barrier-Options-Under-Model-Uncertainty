import numpy as np
import pytest

from robust_hedging.models.regime_switching import (
    RegimeDrivers,
    RegimeStateParameters,
    RegimeSwitchingParameters,
    simulate_regime_switching,
)


def parameters() -> RegimeSwitchingParameters:
    return RegimeSwitchingParameters(
        s0=100.0,
        r=0.0,
        q=0.0,
        maturity=0.25,
        low=RegimeStateParameters(0.0225, 3.0, 0.0225, 0.3, -0.5),
        high=RegimeStateParameters(0.09, 1.5, 0.09, 0.8, -0.8),
        transition_matrix=((0.98, 0.02), (0.05, 0.95)),
        initial_high_probability=0.2,
    )


def test_regime_parameters_reject_invalid_transition_matrix() -> None:
    base = parameters()
    with pytest.raises(ValueError, match="sum to one"):
        RegimeSwitchingParameters(
            **{**base.__dict__, "transition_matrix": ((0.9, 0.2), (0.05, 0.95))}
        )


def test_regime_simulation_is_reproducible_and_nonnegative() -> None:
    first = simulate_regime_switching(parameters(), n_paths=1000, n_steps=21, seed=42)
    second = simulate_regime_switching(parameters(), n_paths=1000, n_steps=21, seed=42)
    np.testing.assert_array_equal(first.spot, second.spot)
    np.testing.assert_array_equal(first.variance, second.variance)
    np.testing.assert_array_equal(first.regime, second.regime)
    assert np.min(first.spot) > 0.0
    assert np.min(first.variance) >= 0.0


def test_absorbing_regimes_and_initial_state_selection_are_exact() -> None:
    active = parameters()
    active = RegimeSwitchingParameters(
        **{
            **active.__dict__,
            "transition_matrix": ((1.0, 0.0), (0.0, 1.0)),
            "initial_high_probability": 0.5,
        }
    )
    drivers = RegimeDrivers(
        initial_uniform=np.array([0.9, 0.1]),
        variance_normal=np.zeros((2, 3)),
        spot_independent_normal=np.zeros((2, 3)),
        transition_uniform=np.full((2, 3), 0.5),
    )
    paths = simulate_regime_switching(active, n_paths=2, n_steps=3, drivers=drivers)
    np.testing.assert_array_equal(paths.regime[0], 0)
    np.testing.assert_array_equal(paths.regime[1], 1)
    assert paths.variance[0, 0] == active.low.v0
    assert paths.variance[1, 0] == active.high.v0


def test_regime_driver_uniforms_must_be_unit_interval() -> None:
    drivers = RegimeDrivers(
        initial_uniform=np.array([1.0]),
        variance_normal=np.zeros((1, 1)),
        spot_independent_normal=np.zeros((1, 1)),
        transition_uniform=np.zeros((1, 1)),
    )
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        simulate_regime_switching(parameters(), n_paths=1, n_steps=1, drivers=drivers)


def test_time_dependent_matrix_can_force_a_late_transition() -> None:
    active = RegimeSwitchingParameters(
        **{
            **parameters().__dict__,
            "transition_matrix": ((1.0, 0.0), (0.0, 1.0)),
            "initial_high_probability": 0.0,
        }
    )
    drivers = RegimeDrivers(
        initial_uniform=np.array([0.5]),
        variance_normal=np.zeros((1, 4)),
        spot_independent_normal=np.zeros((1, 4)),
        transition_uniform=np.full((1, 4), 0.5),
    )
    matrices = np.repeat(np.eye(2)[None, :, :], 4, axis=0)
    matrices[2] = np.array(((0.0, 1.0), (0.0, 1.0)))

    paths = simulate_regime_switching(
        active, n_paths=1, n_steps=4, drivers=drivers, transition_matrices=matrices
    )

    np.testing.assert_array_equal(paths.regime[0], np.array([0, 0, 0, 1, 1]))
