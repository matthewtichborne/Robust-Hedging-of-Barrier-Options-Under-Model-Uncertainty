from dataclasses import asdict

from robust_hedging.validation.phase_eight import frozen_development_trials


def test_phase_eight_grid_is_bounded_unique_and_one_factor_at_a_time() -> None:
    trials = frozen_development_trials()
    baseline = asdict(trials[0])

    assert len(trials) == 10
    assert len({trial.trial_id for trial in trials}) == 10
    for trial in trials[1:]:
        candidate = asdict(trial)
        changed_fields = {
            key for key, value in candidate.items() if key != "trial_id" and value != baseline[key]
        }
        assert len(changed_fields) == 1


def test_phase_eight_grid_covers_every_predeclared_factor() -> None:
    trials = {trial.trial_id: trial for trial in frozen_development_trials()}

    assert set(trials) == {
        "baseline",
        "architecture_64",
        "residual",
        "variance_hidden",
        "beta_0_5",
        "beta_2",
        "learning_rate_0_001",
        "updates_80",
        "train_cost_zero",
        "steps_63",
    }
