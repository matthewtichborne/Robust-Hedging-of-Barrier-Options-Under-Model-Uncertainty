"""Final strategy artifacts prepared without accessing the final manifest."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robust_hedging.derivatives.barrier import up_and_out_call_payoff
from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.evaluation.environments import development_environment_paths
from robust_hedging.hedging.minimum_variance import fit_minimum_variance_hedge
from robust_hedging.policies.network import NeuralHedgePolicy, PolicySpecification
from robust_hedging.training.checkpoints import save_policy_checkpoint
from robust_hedging.training.engine import prepare_torch_batch, train_policy


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_final_strategy_artifacts(project_root: Path) -> dict[str, Any]:
    """Create fixed nominal, ridge, and premium artifacts before final access."""
    output = project_root / "artifacts" / "phase_eleven"
    report_path = project_root / "reports" / "final_strategy_preparation.json"
    if output.exists() or report_path.exists():
        raise RuntimeError("final strategy artifacts already exist")
    output.mkdir(parents=True)
    contract = UpAndOutCall(100.0, 120.0, 0.25)
    training_paths = development_environment_paths(
        "nominal_heston", n_paths=2048, n_steps=21, seed=20261601
    )
    torch.manual_seed(20261611)
    nominal_policy = NeuralHedgePolicy(PolicySpecification())
    training = train_policy(
        nominal_policy,
        prepare_torch_batch(training_paths, contract),
        cost_rate=0.0005,
        updates=120,
        learning_rate=0.002,
        batch_size=512,
        seed=20261611,
    )
    nominal_path = output / "nominal_neural.pt"
    save_policy_checkpoint(nominal_policy, nominal_path)

    ridge_files: dict[str, str] = {}
    premium_values: dict[str, float] = {}
    for steps, premium_seed in ((21, 20261621), (63, 20261622)):
        fit_paths = development_environment_paths(
            "nominal_heston", n_paths=20_000, n_steps=steps, seed=20260906
        )
        pricing_paths = development_environment_paths(
            "nominal_heston", n_paths=200_000, n_steps=steps, seed=premium_seed
        )
        for barrier in (115.0, 120.0, 130.0):
            active_contract = UpAndOutCall(100.0, barrier, 0.25)
            hedge = fit_minimum_variance_hedge(
                spot=fit_paths.spot,
                variance=fit_paths.variance,
                times=fit_paths.times,
                contract=active_contract,
                rate=0.0,
                dividend_yield=0.0,
                reference_sigma=0.2,
                variance_scale=0.04,
                ridge_alpha=1e-6,
                position_bounds=(-2.0, 2.0),
            )
            ridge_path = output / f"minimum_variance_h{int(barrier)}_n{steps}.npy"
            np.save(ridge_path, hedge.hedge_coefficients, allow_pickle=False)
            ridge_files[ridge_path.name] = _sha256(ridge_path)
            premium_values[f"h{int(barrier)}_n{steps}"] = float(
                np.mean(up_and_out_call_payoff(pricing_paths.spot, active_contract))
            )
    premium_path = output / "nominal_premiums.json"
    premium_path.write_text(json.dumps(premium_values, indent=2, sort_keys=True) + "\n")
    report: dict[str, Any] = {
        "final_manifest_accessed": False,
        "final_paths_simulated": False,
        "nominal_checkpoint": nominal_path.name,
        "nominal_checkpoint_sha256": _sha256(nominal_path),
        "nominal_training_initial_cvar": training.initial_objective,
        "nominal_training_final_cvar": training.final_objective,
        "minimum_variance_files": ridge_files,
        "nominal_premiums_file": premium_path.name,
        "nominal_premiums_sha256": _sha256(premium_path),
        "nominal_premiums": premium_values,
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report
