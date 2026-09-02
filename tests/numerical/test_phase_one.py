import numpy as np
import pytest

from robust_hedging.models.gbm import GBMParameters, simulate_exact_gbm
from robust_hedging.validation.phase_one import aggregate_standard_normals, validate_phase_one


def test_nested_normals_preserve_terminal_brownian_driver() -> None:
    fine = np.arange(24, dtype=np.float64).reshape(2, 12) / 10.0
    coarse = aggregate_standard_normals(fine, n_steps=3)
    np.testing.assert_allclose(coarse.sum(axis=1) / np.sqrt(3), fine.sum(axis=1) / np.sqrt(12))

    parameters = GBMParameters(s0=100.0, r=0.02, q=0.0, sigma=0.3, maturity=1.0)
    fine_paths = simulate_exact_gbm(parameters, n_paths=2, n_steps=12, standard_normals=fine)
    coarse_paths = simulate_exact_gbm(parameters, n_paths=2, n_steps=3, standard_normals=coarse)
    np.testing.assert_allclose(fine_paths.spot[:, -1], coarse_paths.spot[:, -1], rtol=1e-14)


def test_phase_one_frozen_smoke_experiment_passes() -> None:
    report = validate_phase_one(
        GBMParameters(s0=100.0, r=0.0, q=0.0, sigma=0.2, maturity=0.25),
        strike=100.0,
        n_paths=30_000,
        max_steps=126,
        seed=20260828,
    )
    assert report.passed
    assert report.call_confidence_interval_low <= report.analytic_call_price
    assert report.analytic_call_price <= report.call_confidence_interval_high
    standard_deviations = [result.standard_deviation for result in report.hedge_grid_results]
    assert all(
        later < earlier
        for earlier, later in zip(standard_deviations, standard_deviations[1:], strict=False)
    )
    assert report.paired_difference_standard_error < report.independent_difference_standard_error


def test_phase_one_rejects_nonzero_dividend_yield_until_accounting_supports_it() -> None:
    with pytest.raises(ValueError, match="q = 0"):
        validate_phase_one(
            GBMParameters(s0=100.0, r=0.0, q=0.01, sigma=0.2, maturity=0.25),
            strike=100.0,
            n_paths=10,
            max_steps=126,
            seed=1,
        )
