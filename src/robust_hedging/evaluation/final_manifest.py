"""Deterministic Phase 10 final-stress manifest generation without path simulation."""

import hashlib
import itertools
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from robust_hedging.training.environments import HestonTrainingRanges

FINAL_CATEGORY_COUNTS = {
    "nominal_heston": 1,
    "heston_interpolation": 4,
    "heston_corners": 4,
    "heston_single_boundary_extrapolation": 4,
    "bates_low_intensity": 2,
    "bates_high_intensity": 2,
    "bates_negative_jump": 2,
    "bates_symmetric_control": 1,
    "regime_persistent_high": 2,
    "regime_late_transition": 2,
}


@dataclass(frozen=True)
class FinalStressEnvironment:
    environment_id: str
    category: str
    family: str
    parameters: dict[str, Any]
    path_seeds: tuple[int, int, int]
    bootstrap_seed: int


@dataclass(frozen=True)
class FinalStressManifest:
    schema_version: int
    generator: str
    generator_seed: int
    path_seed_base: int
    bootstrap_seed_base: int
    environments: tuple[FinalStressEnvironment, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FinalManifestValidationReport:
    environment_count: int
    category_counts: dict[str, int]
    unique_environment_ids: bool
    unique_path_seeds: bool
    unique_bootstrap_seeds: bool
    seed_namespaces_are_disjoint: bool
    interpolation_inside_training_range: bool
    corners_on_training_bounds: bool
    extrapolations_cross_exactly_one_boundary: bool
    contains_feller_satisfying_heston: bool
    contains_feller_violating_heston: bool
    bates_categories_valid: bool
    regime_categories_valid: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _latin_hypercube(
    rng: np.random.Generator, n_rows: int, bounds: tuple[tuple[float, float], ...]
) -> np.ndarray:
    values = np.empty((n_rows, len(bounds)), dtype=np.float64)
    for column, (lower, upper) in enumerate(bounds):
        strata = rng.permutation(n_rows)
        unit = (strata + rng.random(n_rows)) / n_rows
        values[:, column] = lower + (upper - lower) * unit
    return values


def _heston_parameters(row: np.ndarray) -> dict[str, float]:
    return {
        "v0": float(row[0] ** 2),
        "kappa": float(row[2]),
        "theta": float(row[1] ** 2),
        "xi": float(row[3]),
        "rho": float(row[4]),
    }


def _heston_row(parameters: dict[str, Any]) -> np.ndarray:
    return np.array(
        [
            math.sqrt(float(parameters["v0"])),
            math.sqrt(float(parameters["theta"])),
            float(parameters["kappa"]),
            float(parameters["xi"]),
            float(parameters["rho"]),
        ],
        dtype=np.float64,
    )


def _add_environment(
    environments: list[FinalStressEnvironment],
    *,
    category: str,
    family: str,
    parameters: dict[str, Any],
    path_seed_base: int,
    bootstrap_seed_base: int,
) -> None:
    category_index = sum(item.category == category for item in environments) + 1
    global_index = len(environments)
    first_path_seed = path_seed_base + 3 * global_index
    environments.append(
        FinalStressEnvironment(
            environment_id=f"{category}_{category_index:02d}",
            category=category,
            family=family,
            parameters=parameters,
            path_seeds=(first_path_seed, first_path_seed + 1, first_path_seed + 2),
            bootstrap_seed=bootstrap_seed_base + global_index,
        )
    )


def generate_final_stress_manifest(
    *, generator_seed: int, path_seed_base: int, bootstrap_seed_base: int
) -> FinalStressManifest:
    """Generate exact parameter records only; stochastic paths are not simulated."""
    rng = np.random.default_rng(generator_seed)
    ranges = HestonTrainingRanges()
    bounds = tuple(getattr(ranges, name) for name in ranges.__dict__)
    environments: list[FinalStressEnvironment] = []
    _add_environment(
        environments,
        category="nominal_heston",
        family="heston",
        parameters={"v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7},
        path_seed_base=path_seed_base,
        bootstrap_seed_base=bootstrap_seed_base,
    )

    interpolation_rows = _latin_hypercube(rng, 4, bounds)
    for row in interpolation_rows:
        _add_environment(
            environments,
            category="heston_interpolation",
            family="heston",
            parameters=_heston_parameters(row),
            path_seed_base=path_seed_base,
            bootstrap_seed_base=bootstrap_seed_base,
        )

    lower = np.array([item[0] for item in bounds], dtype=np.float64)
    upper = np.array([item[1] for item in bounds], dtype=np.float64)
    corner_bits = list(itertools.product((0, 1), repeat=5))
    rng.shuffle(corner_bits)
    required = [(0, 1, 1, 0, 0), (1, 0, 0, 1, 1)]
    selected_bits = required + [bits for bits in corner_bits if bits not in required][:2]
    for bits in selected_bits:
        row = np.where(np.asarray(bits, dtype=bool), upper, lower)
        _add_environment(
            environments,
            category="heston_corners",
            family="heston",
            parameters=_heston_parameters(row),
            path_seed_base=path_seed_base,
            bootstrap_seed_base=bootstrap_seed_base,
        )

    extrapolation_rows = _latin_hypercube(rng, 4, bounds)
    dimensions = rng.choice(5, size=4, replace=False)
    outside = (
        (0.10, 0.38),
        (0.10, 0.38),
        (0.35, 5.75),
        (0.12, 1.15),
        (-0.96, -0.10),
    )
    for index, row in enumerate(extrapolation_rows):
        dimension = int(dimensions[index])
        side = int(rng.integers(0, 2))
        row[dimension] = outside[dimension][side]
        parameters: dict[str, Any] = _heston_parameters(row)
        parameters["extrapolated_field"] = tuple(ranges.__dict__)[dimension]
        parameters["extrapolated_side"] = "lower" if side == 0 else "upper"
        _add_environment(
            environments,
            category="heston_single_boundary_extrapolation",
            family="heston",
            parameters=parameters,
            path_seed_base=path_seed_base,
            bootstrap_seed_base=bootstrap_seed_base,
        )

    bates_rules = (
        ("bates_low_intensity", 2, (0.15, 0.50), (-0.08, 0.02), (0.05, 0.15)),
        ("bates_high_intensity", 2, (1.50, 3.00), (-0.12, 0.00), (0.12, 0.25)),
        ("bates_negative_jump", 2, (0.50, 1.50), (-0.25, -0.12), (0.10, 0.25)),
    )
    for category, count, intensity, mean_jump, jump_volatility in bates_rules:
        backgrounds = _latin_hypercube(rng, count, bounds)
        jump_draws = _latin_hypercube(rng, count, (intensity, mean_jump, jump_volatility))
        for background, jump in zip(backgrounds, jump_draws, strict=True):
            _add_environment(
                environments,
                category=category,
                family="bates",
                parameters={
                    "heston": _heston_parameters(background),
                    "jump_intensity": float(jump[0]),
                    "mean_log_jump": float(jump[1]),
                    "jump_volatility": float(jump[2]),
                },
                path_seed_base=path_seed_base,
                bootstrap_seed_base=bootstrap_seed_base,
            )
    symmetric_background = _latin_hypercube(rng, 1, bounds)[0]
    _add_environment(
        environments,
        category="bates_symmetric_control",
        family="bates",
        parameters={
            "heston": _heston_parameters(symmetric_background),
            "jump_intensity": float(rng.uniform(0.5, 1.0)),
            "mean_log_jump": 0.0,
            "jump_volatility": float(rng.uniform(0.10, 0.20)),
        },
        path_seed_base=path_seed_base,
        bootstrap_seed_base=bootstrap_seed_base,
    )

    for _ in range(2):
        low_to_high = float(rng.uniform(1.0, 4.0))
        high_to_low = float(rng.uniform(0.10, 0.80))
        _add_environment(
            environments,
            category="regime_persistent_high",
            family="regime",
            parameters={
                "low": {"v0": 0.0225, "kappa": 3.0, "theta": 0.0225, "xi": 0.3, "rho": -0.5},
                "high": {"v0": 0.1225, "kappa": 1.0, "theta": 0.1225, "xi": 0.9, "rho": -0.85},
                "transition_rule": "continuous_time_intensities",
                "low_to_high_intensity_per_year": low_to_high,
                "high_to_low_intensity_per_year": high_to_low,
                "initial_high_probability": float(rng.uniform(0.50, 0.90)),
            },
            path_seed_base=path_seed_base,
            bootstrap_seed_base=bootstrap_seed_base,
        )
    for _ in range(2):
        _add_environment(
            environments,
            category="regime_late_transition",
            family="regime",
            parameters={
                "low": {"v0": 0.0225, "kappa": 3.0, "theta": 0.0225, "xi": 0.3, "rho": -0.5},
                "high": {"v0": 0.1225, "kappa": 1.0, "theta": 0.1225, "xi": 0.9, "rho": -0.85},
                "transition_rule": "forced_low_to_high_at_fraction",
                "transition_time_fraction": float(rng.uniform(0.70, 0.90)),
                "initial_high_probability": 0.0,
                "high_is_absorbing_after_transition": True,
            },
            path_seed_base=path_seed_base,
            bootstrap_seed_base=bootstrap_seed_base,
        )
    return FinalStressManifest(
        schema_version=1,
        generator="phase10_stratified_pcg64_v1",
        generator_seed=generator_seed,
        path_seed_base=path_seed_base,
        bootstrap_seed_base=bootstrap_seed_base,
        environments=tuple(environments),
    )


def validate_final_stress_manifest(
    manifest: FinalStressManifest,
) -> FinalManifestValidationReport:
    """Validate structural and economic invariants without simulating paths."""
    ranges = HestonTrainingRanges()
    names = tuple(ranges.__dict__)
    bounds = tuple(getattr(ranges, name) for name in names)
    counts = {
        category: sum(item.category == category for item in manifest.environments)
        for category in FINAL_CATEGORY_COUNTS
    }
    ids = [item.environment_id for item in manifest.environments]
    path_seeds = [seed for item in manifest.environments for seed in item.path_seeds]
    bootstrap_seeds = [item.bootstrap_seed for item in manifest.environments]
    interpolation_ok = True
    corners_ok = True
    extrapolation_ok = True
    feller_ratios: list[float] = []
    bates_ok = True
    regime_ok = True
    for environment in manifest.environments:
        if environment.family == "heston":
            row = _heston_row(environment.parameters)
            feller_ratios.append(2.0 * row[2] * row[1] ** 2 / row[3] ** 2)
            if environment.category == "heston_interpolation":
                interpolation_ok &= all(
                    low < value < high for value, (low, high) in zip(row, bounds, strict=True)
                )
            if environment.category == "heston_corners":
                corners_ok &= all(value in bound for value, bound in zip(row, bounds, strict=True))
            if environment.category == "heston_single_boundary_extrapolation":
                outside_count = sum(
                    not low <= value <= high for value, (low, high) in zip(row, bounds, strict=True)
                )
                extrapolation_ok &= outside_count == 1
        elif environment.family == "bates":
            heston = environment.parameters["heston"]
            row = _heston_row(heston)
            feller_ratios.append(2.0 * row[2] * row[1] ** 2 / row[3] ** 2)
            intensity = float(environment.parameters["jump_intensity"])
            mean_jump = float(environment.parameters["mean_log_jump"])
            jump_volatility = float(environment.parameters["jump_volatility"])
            bates_ok &= intensity >= 0.0 and jump_volatility >= 0.0
            bates_bounds = {
                "bates_low_intensity": ((0.15, 0.50), (-0.08, 0.02), (0.05, 0.15)),
                "bates_high_intensity": ((1.50, 3.00), (-0.12, 0.00), (0.12, 0.25)),
                "bates_negative_jump": ((0.50, 1.50), (-0.25, -0.12), (0.10, 0.25)),
                "bates_symmetric_control": ((0.50, 1.00), (0.0, 0.0), (0.10, 0.20)),
            }
            category_bounds = bates_bounds.get(environment.category)
            if category_bounds is None:
                bates_ok = False
            else:
                values = (intensity, mean_jump, jump_volatility)
                bates_ok &= all(
                    lower <= value <= upper
                    for value, (lower, upper) in zip(values, category_bounds, strict=True)
                )
        elif environment.family == "regime":
            rule = environment.parameters.get("transition_rule")
            if environment.category == "regime_persistent_high":
                regime_ok &= rule == "continuous_time_intensities"
                low_to_high = float(environment.parameters["low_to_high_intensity_per_year"])
                high_to_low = float(environment.parameters["high_to_low_intensity_per_year"])
                initial_high = float(environment.parameters["initial_high_probability"])
                regime_ok &= (
                    1.0 <= low_to_high <= 4.0
                    and 0.10 <= high_to_low <= 0.80
                    and high_to_low < low_to_high
                    and 0.50 <= initial_high <= 0.90
                )
            elif environment.category == "regime_late_transition":
                transition = float(environment.parameters["transition_time_fraction"])
                regime_ok &= bool(
                    rule == "forced_low_to_high_at_fraction"
                    and 0.70 <= transition <= 0.90
                    and float(environment.parameters["initial_high_probability"]) == 0.0
                    and environment.parameters["high_is_absorbing_after_transition"] is True
                )
            else:
                regime_ok = False
        else:
            bates_ok = False
            regime_ok = False
    bootstrap_unique = len(bootstrap_seeds) == len(set(bootstrap_seeds))
    namespace_values = [manifest.generator_seed, *path_seeds, *bootstrap_seeds]
    namespaces_disjoint = len(namespace_values) == len(set(namespace_values))
    passed = (
        counts == FINAL_CATEGORY_COUNTS
        and len(ids) == len(set(ids))
        and len(path_seeds) == len(set(path_seeds))
        and bootstrap_unique
        and namespaces_disjoint
        and interpolation_ok
        and corners_ok
        and extrapolation_ok
        and any(ratio >= 1.0 for ratio in feller_ratios)
        and any(ratio < 1.0 for ratio in feller_ratios)
        and bates_ok
        and regime_ok
    )
    return FinalManifestValidationReport(
        environment_count=len(manifest.environments),
        category_counts=counts,
        unique_environment_ids=len(ids) == len(set(ids)),
        unique_path_seeds=len(path_seeds) == len(set(path_seeds)),
        unique_bootstrap_seeds=bootstrap_unique,
        seed_namespaces_are_disjoint=namespaces_disjoint,
        interpolation_inside_training_range=interpolation_ok,
        corners_on_training_bounds=corners_ok,
        extrapolations_cross_exactly_one_boundary=extrapolation_ok,
        contains_feller_satisfying_heston=any(ratio >= 1.0 for ratio in feller_ratios),
        contains_feller_violating_heston=any(ratio < 1.0 for ratio in feller_ratios),
        bates_categories_valid=bates_ok,
        regime_categories_valid=regime_ok,
        passed=passed,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_final_stress_manifest(
    path: Path, *, unlock_final_suite: bool = False, expected_sha256: str | None = None
) -> FinalStressManifest:
    """Load a committed manifest only after an explicit final-suite unlock."""
    if not unlock_final_suite:
        raise PermissionError("final stress manifest requires explicit unlock")
    if expected_sha256 is not None and _sha256(path) != expected_sha256:
        raise ValueError("final stress manifest hash mismatch")
    payload = json.loads(path.read_text())
    environments = tuple(
        FinalStressEnvironment(
            environment_id=item["environment_id"],
            category=item["category"],
            family=item["family"],
            parameters=item["parameters"],
            path_seeds=(item["path_seeds"][0], item["path_seeds"][1], item["path_seeds"][2]),
            bootstrap_seed=item["bootstrap_seed"],
        )
        for item in payload["environments"]
    )
    manifest = FinalStressManifest(
        schema_version=payload["schema_version"],
        generator=payload["generator"],
        generator_seed=payload["generator_seed"],
        path_seed_base=payload["path_seed_base"],
        bootstrap_seed_base=payload["bootstrap_seed_base"],
        environments=environments,
    )
    if not validate_final_stress_manifest(manifest).passed:
        raise ValueError("final stress manifest failed validation")
    return manifest


def write_frozen_final_manifest(project_root: Path) -> tuple[FinalStressManifest, str]:
    """Generate the final manifest once from a clean post-freeze commit."""
    output_path = project_root / "configs" / "final_stress_manifest.yaml"
    audit_path = project_root / "reports" / "final_manifest_generation.json"
    if output_path.exists() or audit_path.exists():
        raise RuntimeError("final stress manifest already exists; refusing to regenerate")
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError("final manifest generation requires a clean frozen worktree")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    manifest = generate_final_stress_manifest(
        generator_seed=20261401, path_seed_base=202614100, bootstrap_seed_base=202615100
    )
    validation = validate_final_stress_manifest(manifest)
    if not validation.passed:
        raise RuntimeError("generated final manifest failed its frozen invariants")
    output_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
    manifest_hash = _sha256(output_path)
    audit = {
        "run_id": "phase-ten-final-manifest-2026-09-03",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": "completed",
        "git_commit": commit,
        "dirty_worktree_before_generation": False,
        "final_experiment_sha256": _sha256(project_root / "configs" / "final_experiment.yaml"),
        "generator_source_sha256": _sha256(Path(__file__)),
        "manifest_sha256": manifest_hash,
        "path_simulation_performed": False,
        "policy_evaluation_performed": False,
        "validation": validation.to_dict(),
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return manifest, manifest_hash
