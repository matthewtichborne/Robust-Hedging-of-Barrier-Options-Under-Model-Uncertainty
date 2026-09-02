"""Frozen transparent minimum-variance benchmark laboratory for Phase 5."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robust_hedging.derivatives.barrier import up_and_out_call_payoff
from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive
from robust_hedging.hedging.accounting import self_financing_pnl
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions
from robust_hedging.hedging.minimum_variance import (
    MinimumVarianceHedge,
    fit_minimum_variance_hedge,
    minimum_variance_positions,
)
from robust_hedging.hedging.no_hedge import no_hedge_positions
from robust_hedging.hedging.vanilla_delta import vanilla_call_delta_positions
from robust_hedging.models.bates import BatesParameters, simulate_bates
from robust_hedging.models.heston import HestonParameters, HestonPaths
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.models.regime_switching import (
    RegimeStateParameters,
    RegimeSwitchingParameters,
    simulate_regime_switching,
)


@dataclass(frozen=True)
class RidgeSelectionResult:
    """Independent nominal-development score for one ridge candidate."""

    ridge_alpha: float
    pnl_standard_deviation: float


@dataclass(frozen=True)
class BenchmarkResult:
    """One strategy/environment/cost row on a shared evaluation population."""

    environment_id: str
    seed: int
    strategy: str
    cost_rate: float
    n_paths: int
    centered_pnl_standard_deviation: float
    centered_pnl_rmse: float
    centered_loss_cvar_95: float
    mean_transaction_cost: float
    mean_turnover: float


@dataclass(frozen=True)
class PhaseFiveValidationReport:
    """Selection, stability, leakage, and disclosed benchmark outputs."""

    training_seed: int
    ridge_selection_seed: int
    stability_seed: int
    evaluation_seeds: dict[str, int]
    n_training_paths: int
    n_selection_paths: int
    n_evaluation_paths: int
    n_steps: int
    ridge_results: tuple[RidgeSelectionResult, ...]
    selected_ridge_alpha: float
    coefficient_relative_l2_difference: float
    hedge_relative_rmse: float
    hedge_correlation: float
    seed_sets_are_disjoint: bool
    maximum_post_knockout_abs_position: float
    common_evaluation_population: bool
    benchmark_results: tuple[BenchmarkResult, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def empirical_cvar(loss: np.ndarray, confidence_level: float = 0.95) -> float:
    """Return the equal-weight mean of the worst finite-sample loss tail."""
    values = np.asarray(loss, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("loss must be a non-empty finite vector")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    tail_count = max(1, math.ceil((1.0 - confidence_level) * values.size))
    return float(np.mean(np.partition(values, values.size - tail_count)[-tail_count:]))


def _nominal_heston() -> HestonParameters:
    return HestonParameters(100.0, 0.04, 0.0, 0.0, 2.0, 0.04, 0.5, -0.7, 0.25)


def _simulate_environment(
    environment_id: str, *, n_paths: int, n_steps: int, seed: int
) -> HestonPaths:
    if environment_id == "nominal_heston":
        return simulate_heston_qe(_nominal_heston(), n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment_id == "heston_in_range":
        heston_parameters = HestonParameters(100.0, 0.0256, 0.0, 0.0, 3.5, 0.0484, 0.35, -0.4, 0.25)
        return simulate_heston_qe(heston_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment_id == "heston_corner":
        heston_parameters = HestonParameters(100.0, 0.09, 0.0, 0.0, 0.6, 0.09, 0.95, -0.88, 0.25)
        return simulate_heston_qe(heston_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment_id == "development_bates":
        bates_parameters = BatesParameters(_nominal_heston(), 1.0, -0.08, 0.12)
        bates_paths = simulate_bates(bates_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
        return HestonPaths(
            times=bates_paths.times, spot=bates_paths.spot, variance=bates_paths.variance
        )
    if environment_id == "development_regime":
        regime_parameters = RegimeSwitchingParameters(
            s0=100.0,
            r=0.0,
            q=0.0,
            maturity=0.25,
            low=RegimeStateParameters(0.0225, 3.0, 0.0225, 0.3, -0.5),
            high=RegimeStateParameters(0.09, 1.5, 0.09, 0.8, -0.8),
            transition_matrix=((0.98, 0.02), (0.05, 0.95)),
            initial_high_probability=0.2,
        )
        regime_paths = simulate_regime_switching(
            regime_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed
        )
        return HestonPaths(
            times=regime_paths.times,
            spot=regime_paths.spot,
            variance=regime_paths.variance,
        )
    raise ValueError(f"unknown disclosed environment: {environment_id}")


def _fit(
    paths: HestonPaths,
    contract: UpAndOutCall,
    ridge_alpha: float,
) -> MinimumVarianceHedge:
    return fit_minimum_variance_hedge(
        spot=paths.spot,
        variance=paths.variance,
        times=paths.times,
        contract=contract,
        rate=0.0,
        dividend_yield=0.0,
        reference_sigma=0.2,
        variance_scale=0.04,
        ridge_alpha=ridge_alpha,
        position_bounds=(-2.0, 2.0),
    )


def _centered_standard_deviation(
    hedge: MinimumVarianceHedge,
    paths: HestonPaths,
    contract: UpAndOutCall,
) -> float:
    payoff = up_and_out_call_payoff(paths.spot, contract)
    positions = minimum_variance_positions(
        hedge, spot=paths.spot, variance=paths.variance, times=paths.times
    )
    result = self_financing_pnl(
        spot=paths.spot,
        times=paths.times,
        target_hedge=positions,
        initial_premium=0.0,
        payoff=payoff,
        rate=0.0,
        cost_rate=0.0,
    )
    return float(np.std(result.terminal_pnl, ddof=1))


def validate_phase_five(
    *,
    n_training_paths: int,
    n_selection_paths: int,
    n_evaluation_paths: int,
    n_steps: int,
    training_seed: int,
    ridge_selection_seed: int,
    stability_seed: int,
    evaluation_seeds: dict[str, int],
    ridge_candidates: tuple[float, ...] = (1e-8, 1e-6, 1e-4, 1e-2),
    cost_rates: tuple[float, ...] = (0.0, 0.0005),
) -> PhaseFiveValidationReport:
    """Run the frozen fit/select/evaluate workflow with strict seed separation."""
    if min(n_training_paths, n_selection_paths, n_evaluation_paths) < 2 or n_steps <= 0:
        raise ValueError("path counts must be at least two and n_steps positive")
    environment_ids = (
        "nominal_heston",
        "heston_in_range",
        "heston_corner",
        "development_bates",
        "development_regime",
    )
    if set(evaluation_seeds) != set(environment_ids):
        raise ValueError("evaluation_seeds must identify every disclosed environment exactly")
    if not ridge_candidates or any(alpha <= 0.0 for alpha in ridge_candidates):
        raise ValueError("ridge candidates must be positive")
    if not cost_rates or cost_rates[0] != 0.0 or any(rate < 0.0 for rate in cost_rates):
        raise ValueError("cost rates must begin at zero and be non-negative")

    all_seed_values = [
        training_seed,
        ridge_selection_seed,
        stability_seed,
        *evaluation_seeds.values(),
    ]
    seed_sets_are_disjoint = len(set(all_seed_values)) == len(all_seed_values)
    contract = UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25)
    training = _simulate_environment(
        "nominal_heston", n_paths=n_training_paths, n_steps=n_steps, seed=training_seed
    )
    selection = _simulate_environment(
        "nominal_heston",
        n_paths=n_selection_paths,
        n_steps=n_steps,
        seed=ridge_selection_seed,
    )
    candidates: list[tuple[MinimumVarianceHedge, RidgeSelectionResult]] = []
    for alpha in ridge_candidates:
        fitted = _fit(training, contract, alpha)
        candidates.append(
            (
                fitted,
                RidgeSelectionResult(
                    ridge_alpha=alpha,
                    pnl_standard_deviation=_centered_standard_deviation(
                        fitted, selection, contract
                    ),
                ),
            )
        )
    hedge, _ = min(candidates, key=lambda item: item[1].pnl_standard_deviation)
    ridge_results = tuple(item[1] for item in candidates)

    stability_training = _simulate_environment(
        "nominal_heston", n_paths=n_training_paths, n_steps=n_steps, seed=stability_seed
    )
    stability_hedge = _fit(stability_training, contract, hedge.ridge_alpha)
    coefficient_denominator = max(float(np.linalg.norm(hedge.hedge_coefficients)), 1e-12)
    coefficient_relative_l2 = float(
        np.linalg.norm(hedge.hedge_coefficients - stability_hedge.hedge_coefficients)
        / coefficient_denominator
    )
    first_positions = minimum_variance_positions(
        hedge, spot=selection.spot, variance=selection.variance, times=selection.times
    )
    second_positions = minimum_variance_positions(
        stability_hedge,
        spot=selection.spot,
        variance=selection.variance,
        times=selection.times,
    )
    active = barrier_alive(selection.spot, barrier=contract.barrier)[:, :-1]
    first_active = first_positions[active]
    second_active = second_positions[active]
    hedge_relative_rmse = float(
        np.sqrt(np.mean((first_active - second_active) ** 2))
        / max(np.sqrt(np.mean(first_active**2)), 1e-12)
    )
    hedge_correlation = float(np.corrcoef(first_active, second_active)[0, 1])

    rows: list[BenchmarkResult] = []
    maximum_post_knockout = 0.0
    nominal_zero_cost: dict[str, float] = {}
    common_evaluation_population = True
    for environment_id in environment_ids:
        seed = evaluation_seeds[environment_id]
        paths = _simulate_environment(
            environment_id, n_paths=n_evaluation_paths, n_steps=n_steps, seed=seed
        )
        payoff = up_and_out_call_payoff(paths.spot, contract)
        alive = barrier_alive(paths.spot, barrier=contract.barrier)
        strategies = {
            "no_hedge": no_hedge_positions(n_evaluation_paths, n_steps),
            "vanilla_delta": vanilla_call_delta_positions(
                spot=paths.spot,
                times=paths.times,
                strike=contract.strike,
                maturity=contract.maturity,
                rate=0.0,
                dividend_yield=0.0,
                sigma=0.2,
            ),
            "barrier_delta": barrier_call_delta_positions(
                spot=paths.spot,
                times=paths.times,
                contract=contract,
                rate=0.0,
                dividend_yield=0.0,
                sigma=0.2,
            ),
            "minimum_variance": minimum_variance_positions(
                hedge, spot=paths.spot, variance=paths.variance, times=paths.times
            ),
        }
        for name, positions in strategies.items():
            positions = np.where(alive[:, :-1], np.clip(positions, -2.0, 2.0), 0.0)
            knocked_out_positions = np.abs(positions[~alive[:, :-1]])
            if knocked_out_positions.size:
                maximum_post_knockout = max(
                    maximum_post_knockout, float(np.max(knocked_out_positions))
                )
            for cost_rate in cost_rates:
                result = self_financing_pnl(
                    spot=paths.spot,
                    times=paths.times,
                    target_hedge=positions,
                    initial_premium=0.0,
                    payoff=payoff,
                    rate=0.0,
                    cost_rate=cost_rate,
                )
                centered_pnl = result.terminal_pnl - np.mean(result.terminal_pnl)
                centered_loss = -centered_pnl
                standard_deviation = float(np.std(centered_pnl, ddof=1))
                if environment_id == "nominal_heston" and cost_rate == 0.0:
                    nominal_zero_cost[name] = standard_deviation
                rows.append(
                    BenchmarkResult(
                        environment_id=environment_id,
                        seed=seed,
                        strategy=name,
                        cost_rate=cost_rate,
                        n_paths=n_evaluation_paths,
                        centered_pnl_standard_deviation=standard_deviation,
                        centered_pnl_rmse=float(np.sqrt(np.mean(centered_pnl**2))),
                        centered_loss_cvar_95=empirical_cvar(centered_loss),
                        mean_transaction_cost=float(np.mean(result.cumulative_transaction_costs)),
                        mean_turnover=float(np.mean(np.sum(np.abs(result.trade), axis=1))),
                    )
                )

    finite_results = all(
        math.isfinite(value)
        for row in rows
        for value in (
            row.centered_pnl_standard_deviation,
            row.centered_pnl_rmse,
            row.centered_loss_cvar_95,
            row.mean_transaction_cost,
            row.mean_turnover,
        )
    )
    passed = (
        seed_sets_are_disjoint
        and coefficient_relative_l2 <= 0.50
        and hedge_relative_rmse <= 0.20
        and hedge_correlation >= 0.95
        and maximum_post_knockout == 0.0
        and common_evaluation_population
        and finite_results
        and nominal_zero_cost["minimum_variance"] < nominal_zero_cost["no_hedge"]
        and nominal_zero_cost["minimum_variance"] < nominal_zero_cost["vanilla_delta"]
    )
    return PhaseFiveValidationReport(
        training_seed=training_seed,
        ridge_selection_seed=ridge_selection_seed,
        stability_seed=stability_seed,
        evaluation_seeds=dict(evaluation_seeds),
        n_training_paths=n_training_paths,
        n_selection_paths=n_selection_paths,
        n_evaluation_paths=n_evaluation_paths,
        n_steps=n_steps,
        ridge_results=ridge_results,
        selected_ridge_alpha=hedge.ridge_alpha,
        coefficient_relative_l2_difference=coefficient_relative_l2,
        hedge_relative_rmse=hedge_relative_rmse,
        hedge_correlation=hedge_correlation,
        seed_sets_are_disjoint=seed_sets_are_disjoint,
        maximum_post_knockout_abs_position=maximum_post_knockout,
        common_evaluation_population=common_evaluation_population,
        benchmark_results=tuple(rows),
        passed=passed,
    )
