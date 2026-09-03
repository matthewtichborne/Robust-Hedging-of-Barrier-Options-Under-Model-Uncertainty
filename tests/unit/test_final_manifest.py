from robust_hedging.evaluation.final_manifest import (
    FINAL_CATEGORY_COUNTS,
    generate_final_stress_manifest,
    validate_final_stress_manifest,
)


def test_final_manifest_generator_is_deterministic_and_seed_sensitive() -> None:
    first = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    repeated = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    changed = generate_final_stress_manifest(
        generator_seed=2, path_seed_base=100_000, bootstrap_seed_base=200_000
    )

    assert first == repeated
    assert first != changed


def test_final_manifest_satisfies_all_frozen_invariants() -> None:
    manifest = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    report = validate_final_stress_manifest(manifest)

    assert report.passed
    assert report.environment_count == sum(FINAL_CATEGORY_COUNTS.values())
    assert report.category_counts == FINAL_CATEGORY_COUNTS
    assert report.seed_namespaces_are_disjoint
    assert report.contains_feller_satisfying_heston
    assert report.contains_feller_violating_heston
