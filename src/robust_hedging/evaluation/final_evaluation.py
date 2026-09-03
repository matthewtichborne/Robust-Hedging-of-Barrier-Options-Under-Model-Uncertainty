"""Frozen Phase 11 final evaluation and audited one-time access."""

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from robust_hedging.derivatives.barrier import up_and_out_call_payoff
from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive
from robust_hedging.evaluation.final_manifest import (
    FinalStressManifest,
    load_final_stress_manifest,
)
from robust_hedging.evaluation.final_paths import final_environment_paths
from robust_hedging.hedging.accounting import self_financing_pnl
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions
from robust_hedging.hedging.minimum_variance import MinimumVarianceHedge, minimum_variance_positions
from robust_hedging.hedging.no_hedge import no_hedge_positions
from robust_hedging.hedging.vanilla_delta import vanilla_call_delta_positions
from robust_hedging.policies.network import NeuralHedgePolicy
from robust_hedging.training.checkpoints import load_policy_checkpoint
from robust_hedging.training.engine import policy_positions, prepare_torch_batch
from robust_hedging.validation.phase_five import empirical_cvar

STRATEGIES = (
    "no_hedge",
    "vanilla_black_scholes_delta",
    "continuous_black_scholes_barrier_delta",
    "frozen_ridge_minimum_variance",
    "fixed_nominal_neural",
    "confirmation_selected_robust_neural",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _conditional_cvar(loss: np.ndarray, mask: np.ndarray) -> float | None:
    return empirical_cvar(loss[mask]) if np.any(mask) else None


def path_metrics(
    *,
    spot: np.ndarray,
    payoff: np.ndarray,
    positions: np.ndarray,
    cost_rate: float,
    nominal_premium: float,
) -> dict[str, float | None]:
    """Calculate every frozen per-population metric with seller-loss orientation."""
    result = self_financing_pnl(
        spot=spot,
        times=np.linspace(0.0, 0.25, spot.shape[1]),
        target_hedge=positions,
        initial_premium=float(np.mean(payoff)),
        payoff=payoff,
        rate=0.0,
        cost_rate=cost_rate,
    )
    loss = result.loss
    centered_pnl = result.terminal_pnl - np.mean(result.terminal_pnl)
    total_seller_loss = loss + float(np.mean(payoff)) - nominal_premium
    trades = result.trade
    turnover = np.sum(np.abs(trades), axis=1)
    return {
        "cvar_95": empirical_cvar(loss),
        "cvar_95_normalized_by_s0": empirical_cvar(loss) / 100.0,
        "terminal_pnl_standard_deviation": float(np.std(result.terminal_pnl, ddof=1)),
        "centered_error_rmse": float(np.sqrt(np.mean(centered_pnl**2))),
        "mean_transaction_cost": float(np.mean(result.cumulative_transaction_costs)),
        "mean_turnover": float(np.mean(turnover)),
        "mean_loss": float(np.mean(loss)),
        "median_loss": float(np.median(loss)),
        "cvar_99": empirical_cvar(loss, 0.99),
        "sample_maximum_loss": float(np.max(loss)),
        "probability_loss_exceeds_5": float(np.mean(loss > 5.0)),
        "interquartile_range": float(np.quantile(loss, 0.75) - np.quantile(loss, 0.25)),
        "position_saturation_rate": float(np.mean(np.abs(positions) >= 1.98)),
        "average_absolute_hedge": float(np.mean(np.abs(positions))),
        "mean_trade_count": float(np.mean(np.sum(np.abs(trades) > 1e-8, axis=1))),
        "total_seller_loss_cvar_95": empirical_cvar(total_seller_loss),
        "total_seller_mean_loss": float(np.mean(total_seller_loss)),
    }


def _mean_ci(values: list[float], *, seed: int, resamples: int) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(resamples, len(array)))
    draws = np.mean(array[indices], axis=1)
    return float(np.mean(array)), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _metric_value(metrics: dict[str, float | None], name: str) -> float:
    value = metrics[name]
    if value is None:
        raise ValueError(f"required metric {name} is unavailable")
    return value


def _ridge_hedge(coefficients: np.ndarray, contract: UpAndOutCall) -> MinimumVarianceHedge:
    return MinimumVarianceHedge(coefficients, 1e-6, contract, 0.0, 0.0, 0.2, 0.04, -2.0, 2.0)


def evaluate_final_manifest(
    manifest: FinalStressManifest,
    *,
    nominal_policy: NeuralHedgePolicy,
    robust_policy: NeuralHedgePolicy,
    ridge_coefficients: dict[tuple[int, int], np.ndarray],
    nominal_premiums: dict[tuple[int, int], float],
    n_paths: int,
    bootstrap_resamples: int,
) -> dict[str, Any]:
    """Evaluate all frozen strategies on common paths without retaining path arrays."""
    rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    headline_seed_cvars: dict[str, dict[str, list[float]]] = {name: {} for name in STRATEGIES}
    metric_names: tuple[str, ...] | None = None
    for environment in manifest.environments:
        for steps in (21, 63):
            populations = [
                final_environment_paths(environment, n_paths=n_paths, n_steps=steps, seed=seed)
                for seed in environment.path_seeds
            ]
            vanilla = [
                vanilla_call_delta_positions(
                    spot=paths.spot,
                    times=paths.times,
                    strike=100.0,
                    maturity=0.25,
                    rate=0.0,
                    dividend_yield=0.0,
                    sigma=0.2,
                )
                for paths in populations
            ]
            for barrier_index, barrier in enumerate((115.0, 120.0, 130.0)):
                contract = UpAndOutCall(100.0, barrier, 0.25)
                ridge = _ridge_hedge(ridge_coefficients[(int(barrier), steps)], contract)
                seed_metrics: dict[tuple[float, str], list[dict[str, float | None]]] = {}
                for paths, vanilla_positions in zip(populations, vanilla, strict=True):
                    payoff = up_and_out_call_payoff(paths.spot, contract)
                    alive = barrier_alive(paths.spot, barrier=barrier)
                    fixed_positions = {
                        "no_hedge": no_hedge_positions(n_paths, steps),
                        "vanilla_black_scholes_delta": vanilla_positions,
                        "continuous_black_scholes_barrier_delta": barrier_call_delta_positions(
                            spot=paths.spot,
                            times=paths.times,
                            contract=contract,
                            rate=0.0,
                            dividend_yield=0.0,
                            sigma=0.2,
                        ),
                        "frozen_ridge_minimum_variance": minimum_variance_positions(
                            ridge, spot=paths.spot, variance=paths.variance, times=paths.times
                        ),
                    }
                    batch = prepare_torch_batch(paths, contract)
                    for cost_rate in (0.0, 0.0001, 0.0005, 0.001):
                        with torch.no_grad():
                            nominal_positions = policy_positions(
                                nominal_policy, batch, cost_rate=cost_rate
                            ).numpy()
                            robust_positions = policy_positions(
                                robust_policy, batch, cost_rate=cost_rate
                            ).numpy()
                        positions_by_strategy = {
                            **fixed_positions,
                            "fixed_nominal_neural": nominal_positions,
                            "confirmation_selected_robust_neural": robust_positions,
                        }
                        for strategy, positions in positions_by_strategy.items():
                            constrained = np.where(
                                alive[:, :-1], np.clip(positions, -2.0, 2.0), 0.0
                            )
                            metrics = path_metrics(
                                spot=paths.spot,
                                payoff=payoff,
                                positions=constrained,
                                cost_rate=cost_rate,
                                nominal_premium=nominal_premiums[(int(barrier), steps)],
                            )
                            near = np.min(np.abs(paths.spot / barrier - 1.0), axis=1) <= 0.05
                            ko = ~alive[:, -1]
                            result = self_financing_pnl(
                                spot=paths.spot,
                                times=paths.times,
                                target_hedge=constrained,
                                initial_premium=float(np.mean(payoff)),
                                payoff=payoff,
                                rate=0.0,
                                cost_rate=cost_rate,
                            )
                            metrics["near_barrier_cvar_95"] = _conditional_cvar(result.loss, near)
                            metrics["far_from_barrier_cvar_95"] = _conditional_cvar(
                                result.loss, ~near
                            )
                            metrics["knockout_cvar_95"] = _conditional_cvar(result.loss, ko)
                            metrics["survival_cvar_95"] = _conditional_cvar(result.loss, ~ko)
                            seed_metrics.setdefault((cost_rate, strategy), []).append(metrics)
                for cost_index, cost_rate in enumerate((0.0, 0.0001, 0.0005, 0.001)):
                    for strategy_index, strategy in enumerate(STRATEGIES):
                        values = seed_metrics[(cost_rate, strategy)]
                        if metric_names is None:
                            metric_names = tuple(values[0])
                        aggregated: dict[str, float | None] = {}
                        for name in metric_names:
                            active = [
                                value for item in values if (value := item[name]) is not None
                            ]
                            aggregated[name] = float(np.mean(active)) if active else None
                        cvars = [_metric_value(item, "cvar_95") for item in values]
                        _, lower, upper = _mean_ci(
                            cvars,
                            seed=environment.bootstrap_seed
                            + barrier_index * 100
                            + steps
                            + cost_index * 10
                            + strategy_index,
                            resamples=bootstrap_resamples,
                        )
                        rows.append(
                            {
                                "environment_id": environment.environment_id,
                                "category": environment.category,
                                "family": environment.family,
                                "strategy": strategy,
                                "barrier": barrier,
                                "rebalance_steps": steps,
                                "cost_rate": cost_rate,
                                "paths_per_seed": n_paths,
                                "seed_count": 3,
                                "premium_convention": (
                                    "environment_mean_for_hedge_only; "
                                    "independent_nominal_heston_for_total_seller"
                                ),
                                **aggregated,
                                "cvar_95_seed_cluster_ci_lower": lower,
                                "cvar_95_seed_cluster_ci_upper": upper,
                                "cvar_95_between_seed_std": float(np.std(cvars, ddof=1)),
                            }
                        )
                        if barrier == 120.0 and steps == 63 and cost_rate == 0.0005:
                            headline_seed_cvars[strategy][environment.environment_id] = cvars
                    if barrier == 120.0 and steps == 63 and cost_rate == 0.0005:
                        robust = [
                            _metric_value(item, "cvar_95")
                            for item in seed_metrics[
                                (cost_rate, "confirmation_selected_robust_neural")
                            ]
                        ]
                        for comparator in STRATEGIES[:-1]:
                            other = [
                                _metric_value(item, "cvar_95")
                                for item in seed_metrics[(cost_rate, comparator)]
                            ]
                            differences = [a - b for a, b in zip(robust, other, strict=True)]
                            mean, lower, upper = _mean_ci(
                                differences,
                                seed=environment.bootstrap_seed
                                + 1000
                                + STRATEGIES.index(comparator),
                                resamples=bootstrap_resamples,
                            )
                            comparisons.append(
                                {
                                    "environment_id": environment.environment_id,
                                    "comparator": comparator,
                                    "difference": "robust_minus_comparator_cvar_95",
                                    "mean": mean,
                                    "ci_lower": lower,
                                    "ci_upper": upper,
                                    "bootstrap_unit": "paired_path_seed_cluster",
                                }
                            )
    headline: list[dict[str, Any]] = []
    for strategy_index, strategy in enumerate(STRATEGIES):
        by_environment = headline_seed_cvars[strategy]
        environment_means = {
            name: float(np.mean(values)) for name, values in by_environment.items()
        }
        matrix = np.asarray(list(by_environment.values()), dtype=np.float64)
        rng = np.random.default_rng(manifest.bootstrap_seed_base + 5000 + strategy_index)
        indices = rng.integers(0, 3, size=(bootstrap_resamples, matrix.shape[0]))
        sampled = matrix[np.arange(matrix.shape[0])[None, :], indices]
        worst_draws = np.max(sampled, axis=1)
        worst_environment = max(environment_means, key=environment_means.__getitem__)
        headline.append(
            {
                "strategy": strategy,
                "barrier": 120.0,
                "rebalance_steps": 63,
                "cost_rate": 0.0005,
                "paths_per_environment": 3 * n_paths,
                "environment_count": len(by_environment),
                "mean_environment_cvar_95": float(np.mean(list(environment_means.values()))),
                "worst_environment_cvar_95": environment_means[worst_environment],
                "worst_environment_id": worst_environment,
                "worst_environment_ci_lower": float(np.quantile(worst_draws, 0.025)),
                "worst_environment_ci_upper": float(np.quantile(worst_draws, 0.975)),
                "bootstrap_unit": "path_seed_cluster_with_environment_maximum",
            }
        )
    return {"metrics": rows, "paired_comparisons": comparisons, "headline": headline}


def run_frozen_final_evaluation(project_root: Path) -> dict[str, Any]:
    """Unlock final data once, audit access, and write complete result artifacts."""
    report_dir = project_root / "reports" / "final"
    audit_path = report_dir / "final_access.json"
    if audit_path.exists():
        raise RuntimeError("final evaluation was already accessed; refusing to run again")
    status = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError("final evaluation requires a clean committed worktree")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=project_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    manifest_path = project_root / "configs" / "final_stress_manifest.yaml"
    expected_manifest_hash = "9fc4958725496709bc6304ee3b384313e137b54204a4da61675eb7cac5d84b92"
    report_dir.mkdir(parents=True)
    audit: dict[str, Any] = {
        "run_id": "phase-eleven-final-2026-09-03",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": "started",
        "git_commit": commit,
        "dirty_worktree_before_access": False,
        "final_experiment_sha256": _sha256(project_root / "configs" / "final_experiment.yaml"),
        "manifest_sha256": _sha256(manifest_path),
        "selected_checkpoint_sha256": _sha256(
            project_root / "artifacts/phase_nine_candidates/simplified_latent_beta2.pt"
        ),
    }
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    try:
        manifest = load_final_stress_manifest(
            manifest_path, unlock_final_suite=True, expected_sha256=expected_manifest_hash
        )
        artifact_dir = project_root / "artifacts" / "phase_eleven"
        nominal_policy = load_policy_checkpoint(artifact_dir / "nominal_neural.pt")
        robust_policy = load_policy_checkpoint(
            project_root / "artifacts/phase_nine_candidates/simplified_latent_beta2.pt"
        )
        ridge = {
            (barrier, steps): np.load(
                artifact_dir / f"minimum_variance_h{barrier}_n{steps}.npy", allow_pickle=False
            )
            for barrier in (115, 120, 130)
            for steps in (21, 63)
        }
        premium_payload = json.loads((artifact_dir / "nominal_premiums.json").read_text())
        premiums = {
            (barrier, steps): float(premium_payload[f"h{barrier}_n{steps}"])
            for barrier in (115, 120, 130)
            for steps in (21, 63)
        }
        results = evaluate_final_manifest(
            manifest,
            nominal_policy=nominal_policy,
            robust_policy=robust_policy,
            ridge_coefficients=ridge,
            nominal_premiums=premiums,
            n_paths=20_000,
            bootstrap_resamples=2_000,
        )
        output_hashes: dict[str, str] = {}
        for key in ("metrics", "paired_comparisons", "headline"):
            path = report_dir / f"{key}.json"
            path.write_text(json.dumps(results[key], indent=2, sort_keys=True) + "\n")
            output_hashes[path.name] = _sha256(path)
        audit["status"] = "completed"
        audit["output_sha256"] = output_hashes
        audit["metric_row_count"] = len(results["metrics"])
        audit["paired_comparison_count"] = len(results["paired_comparisons"])
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        return results
    except Exception as error:
        audit["status"] = "failed"
        audit["error"] = f"{type(error).__name__}: {error}"
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        raise
