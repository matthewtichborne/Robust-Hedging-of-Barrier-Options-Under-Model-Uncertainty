"""One-time Phase 9 confirmation and checkpoint selection."""

import hashlib
import json
import math
import subprocess
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.evaluation.confirmation import (
    CONFIRMATION_ENVIRONMENT_IDS,
    confirmation_environment_paths,
)
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification
from robust_hedging.training.checkpoints import save_policy_checkpoint
from robust_hedging.training.engine import (
    differentiable_hedging_loss,
    policy_positions,
    prepare_torch_batch,
)
from robust_hedging.training.environments import sample_heston_environments
from robust_hedging.training.robust import train_robust_policy
from robust_hedging.validation.phase_five import empirical_cvar


@dataclass(frozen=True)
class ConfirmationCandidateSpecification:
    candidate_id: str
    hidden_width: int
    variance_observable: bool
    beta: float
    learning_rate: float
    training_cost_rate: float
    training_steps: int
    updates: int = 120
    hidden_layers: int = 2
    residual: bool = False
    position_bound: float = 2.0


@dataclass(frozen=True)
class ConfirmationScenarioResult:
    environment_id: str
    n_steps: int
    cost_rate: float
    cvar_95: float
    mean_turnover: float
    mean_transaction_cost: float
    saturation_rate: float


@dataclass(frozen=True)
class ConfirmationCandidateResult:
    specification: ConfirmationCandidateSpecification
    parameter_count: int
    initial_training_objective: float
    final_training_objective: float
    mean_confirmation_cvar_95: float
    worst_confirmation_cvar_95: float
    checkpoint_file: str
    checkpoint_sha256: str
    scenarios: tuple[ConfirmationScenarioResult, ...]


@dataclass(frozen=True)
class PhaseNineValidationReport:
    candidate_count: int
    scenario_count_per_candidate: int
    selected_candidate_id: str
    selected_checkpoint_file: str
    selected_checkpoint_sha256: str
    seed_sets_are_disjoint: bool
    candidates: tuple[ConfirmationCandidateResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def frozen_confirmation_candidates() -> tuple[ConfirmationCandidateSpecification, ...]:
    """Return the three candidates declared before confirmation access."""
    return (
        ConfirmationCandidateSpecification("baseline", 32, True, 1.0, 0.002, 0.0005, 21),
        ConfirmationCandidateSpecification(
            "full_marginal_composition", 64, False, 2.0, 0.001, 0.0, 63
        ),
        ConfirmationCandidateSpecification(
            "simplified_latent_beta2", 32, False, 2.0, 0.002, 0.0005, 21
        ),
    )


def select_confirmation_candidate(
    candidates: tuple[ConfirmationCandidateResult, ...],
) -> ConfirmationCandidateResult:
    """Apply the frozen worst-risk, mean-risk, identifier ordering."""
    if not candidates:
        raise ValueError("at least one confirmation candidate is required")
    return min(
        candidates,
        key=lambda candidate: (
            candidate.worst_confirmation_cvar_95,
            candidate.mean_confirmation_cvar_95,
            candidate.specification.candidate_id,
        ),
    )


def _trades(positions: torch.Tensor) -> torch.Tensor:
    zero = torch.zeros((positions.shape[0], 1), dtype=positions.dtype)
    return torch.cat(
        (zero + positions[:, :1], positions[:, 1:] - positions[:, :-1], -positions[:, -1:]),
        dim=1,
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_phase_nine(
    *,
    candidates: tuple[ConfirmationCandidateSpecification, ...],
    model_seed: int,
    sampler_seed: int,
    training_path_seeds: tuple[int, ...],
    confirmation_seeds: dict[str, int],
    paths_per_training_environment: int,
    minibatch_per_environment: int,
    n_confirmation_paths: int,
    confirmation_steps: tuple[int, ...],
    confirmation_cost_rates: tuple[float, ...],
    checkpoint_directory: Path,
) -> PhaseNineValidationReport:
    """Train frozen candidates and access each confirmation path population once."""
    if not 1 <= len(candidates) <= 3 or len({item.candidate_id for item in candidates}) != len(
        candidates
    ):
        raise ValueError("Phase 9 permits one to three uniquely named candidates")
    if len(training_path_seeds) != 4:
        raise ValueError("four robust training path seeds are required")
    if set(confirmation_seeds) != set(CONFIRMATION_ENVIRONMENT_IDS):
        raise ValueError("confirmation seeds must cover the frozen suite")
    if confirmation_steps != (21, 63) or confirmation_cost_rates != (0.0005, 0.001):
        raise ValueError("confirmation frequencies and costs differ from the freeze")
    seed_values = [model_seed, sampler_seed, *training_path_seeds, *confirmation_seeds.values()]
    seeds_disjoint = len(seed_values) == len(set(seed_values))
    if not seeds_disjoint:
        raise ValueError("training and confirmation seed roles must be disjoint")

    contract = UpAndOutCall(100.0, 120.0, 0.25)
    training_parameters = sample_heston_environments(n_environments=4, seed=sampler_seed)
    all_steps = tuple(
        sorted({item.training_steps for item in candidates} | set(confirmation_steps))
    )
    training_batches = {
        steps: tuple(
            prepare_torch_batch(
                simulate_heston_qe(
                    parameters,
                    n_paths=paths_per_training_environment,
                    n_steps=steps,
                    seed=seed,
                ),
                contract,
            )
            for parameters, seed in zip(training_parameters, training_path_seeds, strict=True)
        )
        for steps in all_steps
    }
    confirmation_batches = {
        (environment_id, steps): prepare_torch_batch(
            confirmation_environment_paths(
                environment_id,
                n_paths=n_confirmation_paths,
                n_steps=steps,
                seed=confirmation_seeds[environment_id],
            ),
            contract,
        )
        for environment_id in CONFIRMATION_ENVIRONMENT_IDS
        for steps in confirmation_steps
    }

    checkpoint_directory.mkdir(parents=True, exist_ok=True)
    candidate_results: list[ConfirmationCandidateResult] = []
    for candidate in candidates:
        torch.manual_seed(model_seed)
        policy = NeuralHedgePolicy(
            PolicySpecification(
                hidden_width=candidate.hidden_width,
                hidden_layers=candidate.hidden_layers,
                position_bound=candidate.position_bound,
                residual=candidate.residual,
                variance_observable=candidate.variance_observable,
            )
        )
        training = train_robust_policy(
            policy,
            training_batches[candidate.training_steps],
            cost_rate=candidate.training_cost_rate,
            updates=candidate.updates,
            learning_rate=candidate.learning_rate,
            batch_size_per_environment=minibatch_per_environment,
            seed=model_seed,
            beta=candidate.beta,
        )
        scenario_results: list[ConfirmationScenarioResult] = []
        for environment_id in CONFIRMATION_ENVIRONMENT_IDS:
            for steps in confirmation_steps:
                batch = confirmation_batches[(environment_id, steps)]
                for cost_rate in confirmation_cost_rates:
                    with torch.no_grad():
                        positions = policy_positions(policy, batch, cost_rate=cost_rate)
                        loss = differentiable_hedging_loss(
                            batch, positions, cost_rate=cost_rate
                        ).numpy()
                        trades = _trades(positions)
                        path_turnover = torch.sum(torch.abs(trades), dim=1)
                        path_cost = cost_rate * torch.sum(batch.spot * torch.abs(trades), dim=1)
                        saturation = torch.mean(
                            (torch.abs(positions) >= 0.99 * candidate.position_bound).float()
                        )
                    scenario_results.append(
                        ConfirmationScenarioResult(
                            environment_id=environment_id,
                            n_steps=steps,
                            cost_rate=cost_rate,
                            cvar_95=empirical_cvar(loss),
                            mean_turnover=float(torch.mean(path_turnover)),
                            mean_transaction_cost=float(torch.mean(path_cost)),
                            saturation_rate=float(saturation),
                        )
                    )
        checkpoint_path = checkpoint_directory / f"{candidate.candidate_id}.pt"
        save_policy_checkpoint(policy, checkpoint_path)
        cvars = np.array([item.cvar_95 for item in scenario_results], dtype=np.float64)
        candidate_results.append(
            ConfirmationCandidateResult(
                specification=candidate,
                parameter_count=sum(parameter.numel() for parameter in policy.parameters()),
                initial_training_objective=training.initial_objective,
                final_training_objective=training.final_objective,
                mean_confirmation_cvar_95=float(np.mean(cvars)),
                worst_confirmation_cvar_95=float(np.max(cvars)),
                checkpoint_file=checkpoint_path.name,
                checkpoint_sha256=_sha256(checkpoint_path),
                scenarios=tuple(scenario_results),
            )
        )
    results = tuple(candidate_results)
    selected = select_confirmation_candidate(results)
    finite = all(
        math.isfinite(value)
        for result in results
        for value in (
            result.initial_training_objective,
            result.final_training_objective,
            result.mean_confirmation_cvar_95,
            result.worst_confirmation_cvar_95,
            *(scenario.cvar_95 for scenario in result.scenarios),
            *(scenario.mean_turnover for scenario in result.scenarios),
            *(scenario.mean_transaction_cost for scenario in result.scenarios),
            *(scenario.saturation_rate for scenario in result.scenarios),
        )
    )
    expected_scenarios = (
        len(CONFIRMATION_ENVIRONMENT_IDS) * len(confirmation_steps) * len(confirmation_cost_rates)
    )
    passed = (
        finite
        and all(
            result.final_training_objective < result.initial_training_objective
            for result in results
        )
        and all(len(result.scenarios) == expected_scenarios for result in results)
        and all(result.checkpoint_sha256 for result in results)
    )
    return PhaseNineValidationReport(
        candidate_count=len(results),
        scenario_count_per_candidate=expected_scenarios,
        selected_candidate_id=selected.specification.candidate_id,
        selected_checkpoint_file=selected.checkpoint_file,
        selected_checkpoint_sha256=selected.checkpoint_sha256,
        seed_sets_are_disjoint=seeds_disjoint,
        candidates=results,
        passed=passed,
    )


def run_frozen_phase_nine(project_root: Path) -> PhaseNineValidationReport:
    """Execute the confirmation once and leave a durable access audit."""
    config_path = project_root / "configs" / "confirmation.yaml"
    lock_path = project_root / "uv.lock"
    audit_path = project_root / "reports" / "confirmation" / "phase_nine.json"
    if audit_path.exists():
        raise RuntimeError("Phase 9 confirmation was already accessed; refusing to run again")
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError("Phase 9 confirmation requires a clean frozen worktree")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit: dict[str, Any] = {
        "run_id": "phase-nine-confirmation-2026-09-03",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": "started",
        "git_commit": commit,
        "dirty_worktree_before_access": False,
        "configuration_sha256": _sha256(config_path),
        "dependency_lock_sha256": _sha256(lock_path),
        "device": "cpu",
        "precision": "torch.float32 policy / numpy.float64 simulation",
    }
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    try:
        report = validate_phase_nine(
            candidates=frozen_confirmation_candidates(),
            model_seed=20261311,
            sampler_seed=20261301,
            training_path_seeds=(20261321, 20261322, 20261323, 20261324),
            confirmation_seeds={
                "confirmation_heston": 20261330,
                "confirmation_bates": 20261331,
                "confirmation_regime": 20261332,
            },
            paths_per_training_environment=512,
            minibatch_per_environment=128,
            n_confirmation_paths=5000,
            confirmation_steps=(21, 63),
            confirmation_cost_rates=(0.0005, 0.001),
            checkpoint_directory=project_root / "artifacts" / "phase_nine_candidates",
        )
        audit["status"] = "completed" if report.passed else "validation_failed"
        audit["report"] = report.to_dict()
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        return report
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = f"{type(error).__name__}: {error}"
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        raise
