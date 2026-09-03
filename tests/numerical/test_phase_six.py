from robust_hedging.validation.phase_six import validate_phase_six


def test_phase_six_frozen_nominal_training_passes() -> None:
    report = validate_phase_six(
        n_steps=21,
        n_training_paths=2048,
        n_evaluation_paths=5000,
        updates=120,
        batch_size=512,
        learning_rate=0.002,
        cost_rate=0.0005,
        policy_seeds=(20261011, 20261012, 20261013),
        training_path_seeds=(20261001, 20261002, 20261003),
        evaluation_seeds={
            "nominal_heston": 20261020,
            "heston_in_range": 20261021,
            "heston_corner": 20261022,
            "development_bates": 20261023,
            "development_regime": 20261024,
        },
        overfit_seed=20261030,
    )
    assert report.passed
    assert len(report.training_results) == 3
    assert report.maximum_post_knockout_abs_position == 0.0
