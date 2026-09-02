from robust_hedging.models.bates import BatesParameters
from robust_hedging.models.heston import HestonParameters
from robust_hedging.models.regime_switching import (
    RegimeStateParameters,
    RegimeSwitchingParameters,
)
from robust_hedging.validation.bates import validate_bates
from robust_hedging.validation.regime import validate_regime_switching


def test_phase_four_frozen_bates_experiment_passes() -> None:
    report = validate_bates(
        BatesParameters(
            heston=HestonParameters(100.0, 0.04, 0.0, 0.0, 2.0, 0.04, 0.5, -0.7, 0.25),
            jump_intensity=1.0,
            mean_log_jump=-0.08,
            jump_volatility=0.12,
        ),
        strike=100.0,
        n_paths=30_000,
        n_steps=63,
        seed=20260904,
    )
    assert report.passed


def test_phase_four_frozen_regime_experiment_passes() -> None:
    report = validate_regime_switching(
        RegimeSwitchingParameters(
            s0=100.0,
            r=0.0,
            q=0.0,
            maturity=0.25,
            low=RegimeStateParameters(0.0225, 3.0, 0.0225, 0.3, -0.5),
            high=RegimeStateParameters(0.09, 1.5, 0.09, 0.8, -0.8),
            transition_matrix=((0.98, 0.02), (0.05, 0.95)),
            initial_high_probability=0.2,
        ),
        n_paths=30_000,
        n_steps=63,
        seed=20260905,
    )
    assert report.passed
