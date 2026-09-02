import numpy as np
import pytest

from robust_hedging.models.heston import (
    HestonParameters,
    correlated_spot_normal,
    generate_heston_drivers,
)
from robust_hedging.models.heston_euler import simulate_heston_euler
from robust_hedging.models.heston_qe import simulate_heston_qe


def nominal_parameters(**overrides: float) -> HestonParameters:
    values = dict(
        s0=100.0,
        v0=0.04,
        r=0.0,
        q=0.0,
        kappa=2.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        maturity=0.25,
    )
    values.update(overrides)
    return HestonParameters(**values)


def test_parameter_validation_and_feller_ratio() -> None:
    assert nominal_parameters().feller_ratio == pytest.approx(0.64)
    assert np.isinf(nominal_parameters(xi=0.0).feller_ratio)
    with pytest.raises(ValueError, match="rho"):
        nominal_parameters(rho=-1.1)
    with pytest.raises(ValueError, match="non-negative"):
        nominal_parameters(v0=-0.01)


def test_correlated_normal_construction_recovers_target() -> None:
    drivers = generate_heston_drivers(n_paths=200_000, n_steps=1, seed=1234)
    correlated = correlated_spot_normal(
        drivers.variance_normal, drivers.spot_independent_normal, -0.7
    )
    empirical = np.corrcoef(drivers.variance_normal.ravel(), correlated.ravel())[0, 1]
    assert empirical == pytest.approx(-0.7, abs=0.004)


@pytest.mark.parametrize("simulator", [simulate_heston_euler, simulate_heston_qe])
def test_heston_schemes_are_reproducible_and_nonnegative(simulator) -> None:
    parameters = nominal_parameters()
    first = simulator(parameters, n_paths=1000, n_steps=21, seed=42)
    second = simulator(parameters, n_paths=1000, n_steps=21, seed=42)
    np.testing.assert_array_equal(first.spot, second.spot)
    np.testing.assert_array_equal(first.variance, second.variance)
    assert np.min(first.variance) >= 0.0
    assert np.min(first.spot) > 0.0


def test_qe_exercises_quadratic_and_exponential_branches() -> None:
    quadratic_parameters = nominal_parameters(xi=0.1)
    quadratic = simulate_heston_qe(quadratic_parameters, n_paths=2000, n_steps=1, seed=7)
    assert np.all(quadratic.variance[:, -1] > 0.0)

    exponential_parameters = nominal_parameters(kappa=0.5, xi=2.0, maturity=1.0)
    exponential = simulate_heston_qe(exponential_parameters, n_paths=5000, n_steps=1, seed=7)
    zero_fraction = np.mean(exponential.variance[:, -1] == 0.0)
    assert 0.0 < zero_fraction < 1.0


def test_deterministic_variance_limit_is_exact_and_shared_by_schemes() -> None:
    parameters = nominal_parameters(v0=0.09, theta=0.04, xi=0.0)
    drivers = generate_heston_drivers(n_paths=100, n_steps=21, seed=99)
    qe = simulate_heston_qe(parameters, n_paths=100, n_steps=21, drivers=drivers)
    euler = simulate_heston_euler(parameters, n_paths=100, n_steps=21, drivers=drivers)
    expected = parameters.theta + (parameters.v0 - parameters.theta) * np.exp(
        -parameters.kappa * qe.times
    )
    expected_paths = np.broadcast_to(expected, qe.variance.shape)
    np.testing.assert_allclose(qe.variance, expected_paths, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(qe.variance, euler.variance)
    np.testing.assert_array_equal(qe.spot, euler.spot)


@pytest.mark.parametrize("simulator", [simulate_heston_euler, simulate_heston_qe])
def test_zero_variance_state_is_absorbing_when_long_run_variance_is_zero(simulator) -> None:
    parameters = nominal_parameters(v0=0.0, theta=0.0, xi=0.5)
    paths = simulator(parameters, n_paths=20, n_steps=7, seed=5)
    np.testing.assert_array_equal(paths.variance, 0.0)
    np.testing.assert_allclose(paths.spot, 100.0)
