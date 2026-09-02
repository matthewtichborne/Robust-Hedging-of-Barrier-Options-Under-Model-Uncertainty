from robust_hedging.validation.phase_five import validate_phase_five


def test_phase_five_frozen_development_benchmark_passes() -> None:
    report = validate_phase_five(
        n_training_paths=20_000,
        n_selection_paths=10_000,
        n_evaluation_paths=20_000,
        n_steps=63,
        training_seed=20260906,
        ridge_selection_seed=20260907,
        stability_seed=20260908,
        evaluation_seeds={
            "nominal_heston": 20260920,
            "heston_in_range": 20260921,
            "heston_corner": 20260922,
            "development_bates": 20260923,
            "development_regime": 20260924,
        },
    )
    assert report.passed
    assert report.seed_sets_are_disjoint
    assert report.maximum_post_knockout_abs_position == 0.0
    assert len(report.benchmark_results) == 40
