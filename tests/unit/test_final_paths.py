from robust_hedging.evaluation.final_manifest import generate_final_stress_manifest
from robust_hedging.evaluation.final_paths import final_environment_paths


def test_every_final_family_builds_paths_on_nonfinal_fixture_seed() -> None:
    manifest = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    by_family = {environment.family: environment for environment in manifest.environments}

    for environment in by_family.values():
        paths = final_environment_paths(environment, n_paths=8, n_steps=7, seed=999)
        assert paths.spot.shape == (8, 8)
        assert paths.variance.shape == (8, 8)


def test_late_transition_final_fixture_is_reproducible() -> None:
    manifest = generate_final_stress_manifest(
        generator_seed=1, path_seed_base=100_000, bootstrap_seed_base=200_000
    )
    environment = next(
        item for item in manifest.environments if item.category == "regime_late_transition"
    )

    first = final_environment_paths(environment, n_paths=16, n_steps=21, seed=999)
    second = final_environment_paths(environment, n_paths=16, n_steps=21, seed=999)
    assert (first.spot == second.spot).all()
    assert (first.variance == second.variance).all()
