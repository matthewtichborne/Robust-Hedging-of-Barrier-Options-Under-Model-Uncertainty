from robust_hedging.validation.phase_seven import validate_phase_seven


def test_phase_seven_frozen_equal_budget_comparison_passes() -> None:
    report = validate_phase_seven(
        n_steps=21,
        updates=120,
        learning_rate=0.002,
        cost_rate=0.0005,
        nominal_paths=2048,
        robust_environments=4,
        robust_paths_per_environment=512,
        nominal_batch_size=512,
        robust_batch_size_per_environment=128,
        beta=1.0,
        model_seeds=(20261111, 20261112, 20261113),
        nominal_path_seeds=(20261101, 20261102, 20261103),
        sampler_seeds=(20261121, 20261122, 20261123),
        robust_path_seeds=(
            (20261141, 20261142, 20261143, 20261144),
            (20261145, 20261146, 20261147, 20261148),
            (20261149, 20261150, 20261151, 20261152),
        ),
        evaluation_seeds={
            "nominal_heston": 20261160,
            "heston_in_range": 20261161,
            "heston_corner": 20261162,
            "development_bates": 20261163,
            "development_regime": 20261164,
        },
        n_evaluation_paths=5000,
    )
    assert report.passed
    assert report.equal_compute_budget
    assert report.parameter_count_nominal == report.parameter_count_robust
