import numpy as np
import pytest

from robust_hedging.models.gbm import GBMParameters, simulate_exact_gbm


def test_zero_volatility_path_is_deterministic() -> None:
    parameters = GBMParameters(s0=100.0, r=0.05, q=0.02, sigma=0.0, maturity=1.0)
    paths = simulate_exact_gbm(parameters, n_paths=3, n_steps=4, seed=7)
    expected = 100.0 * np.exp((0.05 - 0.02) * paths.times)
    np.testing.assert_allclose(paths.spot, np.broadcast_to(expected, paths.spot.shape))


def test_supplied_shocks_give_exact_one_step_transition() -> None:
    parameters = GBMParameters(s0=80.0, r=0.03, q=0.01, sigma=0.4, maturity=0.5)
    paths = simulate_exact_gbm(
        parameters, n_paths=1, n_steps=1, standard_normals=np.array([[1.25]])
    )
    expected = 80.0 * np.exp((0.03 - 0.01 - 0.5 * 0.4**2) * 0.5 + 0.4 * np.sqrt(0.5) * 1.25)
    assert paths.spot[0, -1] == pytest.approx(expected)


def test_seed_reproduces_full_paths() -> None:
    parameters = GBMParameters(s0=100.0, r=0.0, q=0.0, sigma=0.2, maturity=0.25)
    first = simulate_exact_gbm(parameters, n_paths=8, n_steps=5, seed=42)
    second = simulate_exact_gbm(parameters, n_paths=8, n_steps=5, seed=42)
    np.testing.assert_array_equal(first.spot, second.spot)


def test_rejects_invalid_parameters_and_driver_shape() -> None:
    with pytest.raises(ValueError):
        GBMParameters(s0=0.0, r=0.0, q=0.0, sigma=0.2, maturity=1.0)
    parameters = GBMParameters(s0=100.0, r=0.0, q=0.0, sigma=0.2, maturity=1.0)
    with pytest.raises(ValueError, match="shape"):
        simulate_exact_gbm(parameters, n_paths=2, n_steps=3, standard_normals=np.zeros((3, 2)))
