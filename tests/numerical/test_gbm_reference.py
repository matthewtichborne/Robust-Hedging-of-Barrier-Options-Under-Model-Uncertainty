from robust_hedging.models.gbm import GBMParameters
from robust_hedging.validation.gbm_reference import validate_gbm_reference


def test_gbm_reference_experiment_passes_frozen_smoke_tolerances() -> None:
    report = validate_gbm_reference(
        GBMParameters(s0=100.0, r=0.0, q=0.0, sigma=0.2, maturity=0.25),
        strike=100.0,
        n_paths=100_000,
        n_steps=21,
        seed=20260827,
        maximum_standard_errors=4.0,
    )
    assert report.passed
    assert abs(report.terminal_mean_z_score) <= 4.0
    assert abs(report.call_price_z_score) <= 4.0
