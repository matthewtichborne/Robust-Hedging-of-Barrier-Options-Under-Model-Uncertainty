from dataclasses import replace

from robust_hedging.validation.phase_nine import (
    ConfirmationCandidateResult,
    frozen_confirmation_candidates,
    select_confirmation_candidate,
)


def test_phase_nine_has_three_distinct_frozen_candidates() -> None:
    candidates = frozen_confirmation_candidates()

    assert len(candidates) == 3
    assert len({candidate.candidate_id for candidate in candidates}) == 3
    assert candidates[0].candidate_id == "baseline"
    assert candidates[1].candidate_id == "full_marginal_composition"
    assert candidates[2].candidate_id == "simplified_latent_beta2"


def test_confirmation_selection_uses_worst_then_mean_risk() -> None:
    specification = frozen_confirmation_candidates()[0]
    template = ConfirmationCandidateResult(
        specification=specification,
        parameter_count=1,
        initial_training_objective=2.0,
        final_training_objective=1.0,
        mean_confirmation_cvar_95=5.0,
        worst_confirmation_cvar_95=7.0,
        checkpoint_file="a.pt",
        checkpoint_sha256="a",
        scenarios=(),
    )
    lower_mean = replace(
        template,
        specification=replace(specification, candidate_id="lower_mean"),
        mean_confirmation_cvar_95=4.0,
    )
    lower_worst = replace(
        template,
        specification=replace(specification, candidate_id="lower_worst"),
        mean_confirmation_cvar_95=6.0,
        worst_confirmation_cvar_95=6.5,
    )

    assert (
        select_confirmation_candidate(
            (template, lower_mean, lower_worst)
        ).specification.candidate_id
        == "lower_worst"
    )
    assert (
        select_confirmation_candidate((template, lower_mean)).specification.candidate_id
        == "lower_mean"
    )
