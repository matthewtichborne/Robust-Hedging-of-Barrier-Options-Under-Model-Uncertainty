import numpy as np

from robust_hedging.evaluation.final_evaluation import evaluate_final_manifest
from robust_hedging.evaluation.final_manifest import (
    FinalStressManifest,
    generate_final_stress_manifest,
)
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification


def test_complete_final_evaluation_schema_on_nonfinal_fixture() -> None:
    generated = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    manifest = FinalStressManifest(
        generated.schema_version,
        generated.generator,
        generated.generator_seed,
        generated.path_seed_base,
        generated.bootstrap_seed_base,
        generated.environments[:1],
    )
    policy = NeuralHedgePolicy(PolicySpecification())
    ridge = {
        (barrier, steps): np.zeros((steps, 3)) for barrier in (115, 120, 130) for steps in (21, 63)
    }
    premiums = {(barrier, steps): 0.0 for barrier in (115, 120, 130) for steps in (21, 63)}

    report = evaluate_final_manifest(
        manifest,
        nominal_policy=policy,
        robust_policy=policy,
        ridge_coefficients=ridge,
        nominal_premiums=premiums,
        n_paths=16,
        bootstrap_resamples=10,
    )

    assert len(report["metrics"]) == 144
    assert len(report["paired_comparisons"]) == 5
    assert len(report["headline"]) == 6
