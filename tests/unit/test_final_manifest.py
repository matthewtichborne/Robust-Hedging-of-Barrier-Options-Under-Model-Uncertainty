import hashlib
import json

import pytest

from robust_hedging.evaluation.final_manifest import (
    FINAL_CATEGORY_COUNTS,
    generate_final_stress_manifest,
    load_final_stress_manifest,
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


def test_final_manifest_loader_requires_unlock_and_checks_hash(tmp_path) -> None:  # type: ignore[no-untyped-def]
    manifest = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    path = tmp_path / "manifest.yaml"
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    with pytest.raises(PermissionError, match="explicit unlock"):
        load_final_stress_manifest(path)
    assert (
        load_final_stress_manifest(path, unlock_final_suite=True, expected_sha256=digest)
        == manifest
    )
    with pytest.raises(ValueError, match="hash mismatch"):
        load_final_stress_manifest(path, unlock_final_suite=True, expected_sha256="0" * 64)
