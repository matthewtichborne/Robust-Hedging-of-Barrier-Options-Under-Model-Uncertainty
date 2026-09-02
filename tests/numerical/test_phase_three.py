from robust_hedging.models.heston import HestonParameters
from robust_hedging.validation.phase_three import validate_phase_three


def test_phase_three_frozen_smoke_experiment_passes() -> None:
    report = validate_phase_three(
        HestonParameters(
            s0=100.0,
            v0=0.04,
            r=0.0,
            q=0.0,
            kappa=2.0,
            theta=0.04,
            xi=0.5,
            rho=-0.7,
            maturity=0.25,
        ),
        strike=100.0,
        n_paths=30_000,
        max_steps=252,
        seed=20260903,
    )
    assert report.passed
    assert report.minimum_qe_variance >= 0.0
    assert report.minimum_euler_variance >= 0.0
    assert abs(report.empirical_brownian_correlation + 0.7) <= 0.002
