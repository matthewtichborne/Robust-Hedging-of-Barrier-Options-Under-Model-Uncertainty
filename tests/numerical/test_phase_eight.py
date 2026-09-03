from robust_hedging.validation.phase_eight import (
    frozen_development_trials,
    validate_phase_eight,
)


def test_phase_eight_frozen_development_study_passes() -> None:
    report = validate_phase_eight(
        trials=frozen_development_trials(),
        model_seed=20261211,
        sampler_seed=20261201,
        robust_path_seeds=(20261221, 20261222, 20261223, 20261224),
        evaluation_seeds={
            "nominal_heston": 20261230,
            "heston_in_range": 20261231,
            "heston_corner": 20261232,
            "development_bates": 20261233,
            "development_regime": 20261234,
        },
        paths_per_training_environment=256,
        minibatch_per_environment=64,
        n_evaluation_paths=2000,
        evaluation_cost_rate=0.0005,
    )

    assert report.passed
    assert report.trial_count == 10
    assert report.completed_trial_count >= 8
    assert set(report.selections) == {
        "architecture",
        "policy_form",
        "variance_observability",
        "robust_beta",
        "learning_rate",
        "training_duration",
        "training_cost",
        "rebalance_frequency",
    }
