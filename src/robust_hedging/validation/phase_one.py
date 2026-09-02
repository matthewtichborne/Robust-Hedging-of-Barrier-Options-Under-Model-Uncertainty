"""Frozen GBM/Black--Scholes validation laboratory for Phase 1."""

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from robust_hedging.derivatives.vanilla import european_call_payoff
from robust_hedging.hedging.accounting import self_financing_pnl
from robust_hedging.hedging.vanilla_delta import vanilla_call_delta_positions
from robust_hedging.models.gbm import GBMParameters, simulate_exact_gbm
from robust_hedging.pricing.black_scholes import black_scholes_call_price
from robust_hedging.pricing.monte_carlo import estimate_mean, monte_carlo_price

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class HedgeGridResult:
    """Hedging metrics for one common-random-number rebalance grid."""

    steps: int
    mean_pnl: float
    pnl_standard_error: float
    standard_deviation: float
    rmse: float
    mean_transaction_cost: float


@dataclass(frozen=True)
class CostResult:
    """Net hedging metrics at one proportional cost rate."""

    cost_rate: float
    mean_pnl: float
    mean_transaction_cost: float
    rmse: float


@dataclass(frozen=True)
class PhaseOneValidationReport:
    """Machine-readable Phase 1 validation outputs and frozen pass decision."""

    n_paths: int
    max_steps: int
    seed: int
    confidence_level: float
    martingale_estimate: float
    martingale_standard_error: float
    martingale_z_score: float
    analytic_call_price: float
    monte_carlo_call_price: float
    call_price_standard_error: float
    call_confidence_interval_low: float
    call_confidence_interval_high: float
    hedge_grid_results: tuple[HedgeGridResult, ...]
    cost_results: tuple[CostResult, ...]
    common_terminal_max_abs_difference: float
    paired_difference_standard_error: float
    independent_difference_standard_error: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable report data."""
        return asdict(self)


def aggregate_standard_normals(fine_standard_normals: npt.ArrayLike, *, n_steps: int) -> FloatArray:
    """Aggregate fine Brownian increments into a nested coarser grid."""
    fine = np.asarray(fine_standard_normals, dtype=np.float64)
    if fine.ndim != 2 or fine.shape[0] == 0 or fine.shape[1] == 0:
        raise ValueError("fine_standard_normals must be a non-empty two-dimensional array")
    if not np.isfinite(fine).all():
        raise ValueError("fine_standard_normals must be finite")
    max_steps = fine.shape[1]
    if n_steps <= 0 or max_steps % n_steps != 0:
        raise ValueError("n_steps must be a positive divisor of the fine grid")
    block_size = max_steps // n_steps
    return fine.reshape(fine.shape[0], n_steps, block_size).sum(axis=2) / math.sqrt(block_size)


def _hedge_on_grid(
    parameters: GBMParameters,
    *,
    strike: float,
    standard_normals: FloatArray,
    n_steps: int,
    premium: float,
    cost_rate: float,
) -> tuple[HedgeGridResult, FloatArray, FloatArray, FloatArray, FloatArray]:
    normals = aggregate_standard_normals(standard_normals, n_steps=n_steps)
    paths = simulate_exact_gbm(
        parameters,
        n_paths=standard_normals.shape[0],
        n_steps=n_steps,
        standard_normals=normals,
    )
    hedge = vanilla_call_delta_positions(
        spot=paths.spot,
        times=paths.times,
        strike=strike,
        maturity=parameters.maturity,
        rate=parameters.r,
        dividend_yield=parameters.q,
        sigma=parameters.sigma,
    )
    payoff = european_call_payoff(paths.spot[:, -1], strike)
    result = self_financing_pnl(
        spot=paths.spot,
        times=paths.times,
        target_hedge=hedge,
        initial_premium=premium,
        payoff=payoff,
        rate=parameters.r,
        cost_rate=cost_rate,
    )
    standard_deviation = float(np.std(result.terminal_pnl, ddof=1))
    grid_result = HedgeGridResult(
        steps=n_steps,
        mean_pnl=float(np.mean(result.terminal_pnl)),
        pnl_standard_error=standard_deviation / math.sqrt(standard_normals.shape[0]),
        standard_deviation=standard_deviation,
        rmse=float(np.sqrt(np.mean(result.terminal_pnl**2))),
        mean_transaction_cost=float(np.mean(result.cumulative_transaction_costs)),
    )
    return grid_result, result.terminal_pnl, paths.spot[:, -1], paths.times, paths.spot


def validate_phase_one(
    parameters: GBMParameters,
    *,
    strike: float,
    n_paths: int,
    max_steps: int,
    seed: int,
    step_grid: tuple[int, ...] = (1, 7, 21, 63, 126),
    cost_rates: tuple[float, ...] = (0.0, 0.0001, 0.0005, 0.001),
    cost_steps: int = 63,
    confidence_level: float = 0.95,
    maximum_standard_errors: float = 4.0,
) -> PhaseOneValidationReport:
    """Validate pricing, martingale, hedging convergence, costs, and path pairing."""
    if parameters.q != 0.0:
        raise ValueError("Phase 1 self-financing validation currently requires q = 0")
    if n_paths < 2 or max_steps <= 0:
        raise ValueError("n_paths must be at least two and max_steps must be positive")
    if len(step_grid) < 2:
        raise ValueError("step_grid must contain at least two grids")
    if tuple(sorted(set(step_grid))) != step_grid:
        raise ValueError("step_grid must be strictly increasing")
    if any(max_steps % steps != 0 for steps in (*step_grid, cost_steps)):
        raise ValueError("every requested grid must divide max_steps")
    if (
        len(cost_rates) < 2
        or cost_rates[0] != 0.0
        or not all(math.isfinite(rate) for rate in cost_rates)
        or any(rate < 0.0 for rate in cost_rates)
    ):
        raise ValueError("cost_rates must contain zero followed by finite non-negative rates")
    if not math.isfinite(maximum_standard_errors) or maximum_standard_errors <= 0.0:
        raise ValueError("maximum_standard_errors must be finite and positive")

    rng = np.random.default_rng(seed)
    fine_normals = rng.standard_normal((n_paths, max_steps), dtype=np.float64)
    premium = black_scholes_call_price(
        s0=parameters.s0,
        strike=strike,
        maturity=parameters.maturity,
        r=parameters.r,
        q=parameters.q,
        sigma=parameters.sigma,
    )

    hedge_results: list[HedgeGridResult] = []
    pnl_by_steps: dict[int, FloatArray] = {}
    terminal_by_steps: dict[int, FloatArray] = {}
    cost_grid_times: FloatArray | None = None
    cost_grid_spot: FloatArray | None = None
    for steps in step_grid:
        grid_result, pnl, terminal, times, spot = _hedge_on_grid(
            parameters,
            strike=strike,
            standard_normals=fine_normals,
            n_steps=steps,
            premium=premium,
            cost_rate=0.0,
        )
        hedge_results.append(grid_result)
        pnl_by_steps[steps] = pnl
        terminal_by_steps[steps] = terminal
        if steps == cost_steps:
            cost_grid_times = times
            cost_grid_spot = spot

    if cost_grid_spot is None or cost_grid_times is None:
        _, _, _, cost_grid_times, cost_grid_spot = _hedge_on_grid(
            parameters,
            strike=strike,
            standard_normals=fine_normals,
            n_steps=cost_steps,
            premium=premium,
            cost_rate=0.0,
        )

    payoff = european_call_payoff(cost_grid_spot[:, -1], strike)
    cost_grid_hedge = vanilla_call_delta_positions(
        spot=cost_grid_spot,
        times=cost_grid_times,
        strike=strike,
        maturity=parameters.maturity,
        rate=parameters.r,
        dividend_yield=parameters.q,
        sigma=parameters.sigma,
    )
    cost_results: list[CostResult] = []
    for cost_rate in cost_rates:
        result = self_financing_pnl(
            spot=cost_grid_spot,
            times=cost_grid_times,
            target_hedge=cost_grid_hedge,
            initial_premium=premium,
            payoff=payoff,
            rate=parameters.r,
            cost_rate=cost_rate,
        )
        cost_results.append(
            CostResult(
                cost_rate=cost_rate,
                mean_pnl=float(np.mean(result.terminal_pnl)),
                mean_transaction_cost=float(np.mean(result.cumulative_transaction_costs)),
                rmse=float(np.sqrt(np.mean(result.terminal_pnl**2))),
            )
        )

    fine_terminal = terminal_by_steps[step_grid[-1]]
    terminal_mismatch = max(
        float(np.max(np.abs(terminal - fine_terminal))) for terminal in terminal_by_steps.values()
    )
    discounted_terminal = math.exp(-parameters.r * parameters.maturity) * fine_terminal
    martingale = estimate_mean(discounted_terminal, confidence_level=confidence_level)
    martingale_target = parameters.s0 * math.exp(-parameters.q * parameters.maturity)
    martingale_z_score = (
        (martingale.estimate - martingale_target) / martingale.standard_error
        if martingale.standard_error > 0.0
        else 0.0
    )

    call_estimate = monte_carlo_price(
        european_call_payoff(fine_terminal, strike),
        maturity=parameters.maturity,
        rate=parameters.r,
        confidence_level=confidence_level,
    )
    coarse_pnl = pnl_by_steps[step_grid[0]]
    fine_pnl = pnl_by_steps[step_grid[-1]]
    paired_se = float(np.std(fine_pnl - coarse_pnl, ddof=1) / math.sqrt(n_paths))
    independent_se = math.sqrt(
        float(np.var(fine_pnl, ddof=1) + np.var(coarse_pnl, ddof=1)) / n_paths
    )

    hedge_standard_deviations = [result.standard_deviation for result in hedge_results]
    hedge_means_are_consistent = all(
        abs(result.mean_pnl) <= maximum_standard_errors * result.pnl_standard_error
        for result in hedge_results
    )
    hedge_converges = (
        all(
            later < earlier
            for earlier, later in zip(
                hedge_standard_deviations, hedge_standard_deviations[1:], strict=False
            )
        )
        and hedge_standard_deviations[-1] < 0.35 * hedge_standard_deviations[1]
    )
    costs_increase = all(
        later.mean_transaction_cost > earlier.mean_transaction_cost
        and later.mean_pnl < earlier.mean_pnl
        for earlier, later in zip(cost_results, cost_results[1:], strict=False)
    )
    price_is_covered = (
        call_estimate.confidence_interval_low <= premium <= call_estimate.confidence_interval_high
    )
    passed = (
        abs(martingale_z_score) <= maximum_standard_errors
        and price_is_covered
        and hedge_means_are_consistent
        and hedge_converges
        and costs_increase
        and paired_se < independent_se
        and terminal_mismatch <= 1e-10
    )

    return PhaseOneValidationReport(
        n_paths=n_paths,
        max_steps=max_steps,
        seed=seed,
        confidence_level=confidence_level,
        martingale_estimate=martingale.estimate,
        martingale_standard_error=martingale.standard_error,
        martingale_z_score=martingale_z_score,
        analytic_call_price=premium,
        monte_carlo_call_price=call_estimate.estimate,
        call_price_standard_error=call_estimate.standard_error,
        call_confidence_interval_low=call_estimate.confidence_interval_low,
        call_confidence_interval_high=call_estimate.confidence_interval_high,
        hedge_grid_results=tuple(hedge_results),
        cost_results=tuple(cost_results),
        common_terminal_max_abs_difference=terminal_mismatch,
        paired_difference_standard_error=paired_se,
        independent_difference_standard_error=independent_se,
        passed=passed,
    )
