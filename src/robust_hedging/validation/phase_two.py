"""Frozen barrier-option validation laboratory for Phase 2."""

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from robust_hedging.derivatives.barrier import up_and_out_call_payoff
from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive
from robust_hedging.hedging.accounting import self_financing_pnl
from robust_hedging.hedging.barrier_delta import barrier_call_delta_positions
from robust_hedging.hedging.no_hedge import no_hedge_positions
from robust_hedging.models.gbm import GBMParameters, simulate_exact_gbm
from robust_hedging.pricing.barrier_bs import black_scholes_up_and_out_call
from robust_hedging.pricing.barrier_reference import up_and_out_call_price_quadrature
from robust_hedging.pricing.monte_carlo import monte_carlo_price
from robust_hedging.validation.phase_one import aggregate_standard_normals


@dataclass(frozen=True)
class MonitoringGridResult:
    """Discrete barrier-price result at one nested monitoring grid."""

    steps: int
    price: float
    standard_error: float
    knockout_rate: float


@dataclass(frozen=True)
class BarrierHedgeResult:
    """Classical barrier-delta benchmark result at one transaction-cost rate."""

    cost_rate: float
    mean_pnl: float
    standard_deviation: float
    centered_rmse: float
    raw_rmse: float
    mean_transaction_cost: float


@dataclass(frozen=True)
class PhaseTwoValidationReport:
    """Machine-readable Phase 2 validation outputs."""

    n_paths: int
    max_steps: int
    seed: int
    continuous_price: float
    quadrature_price: float
    price_oracle_abs_error: float
    analytic_delta: float
    finite_difference_delta: float
    delta_abs_error: float
    monitoring_results: tuple[MonitoringGridResult, ...]
    no_hedge_standard_deviation: float
    hedge_results: tuple[BarrierHedgeResult, ...]
    maximum_post_knockout_abs_hedge: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serialisable report data."""
        return asdict(self)


def validate_phase_two(
    parameters: GBMParameters,
    contract: UpAndOutCall,
    *,
    n_paths: int,
    max_steps: int,
    seed: int,
    monitoring_grids: tuple[int, ...] = (7, 21, 63, 126, 252),
    hedge_steps: int = 63,
    cost_rates: tuple[float, ...] = (0.0, 0.0005),
) -> PhaseTwoValidationReport:
    """Validate barrier formula, delta, monitoring, and classical hedge accounting."""
    if parameters.q != 0.0:
        raise ValueError("Phase 2 self-financing validation currently requires q = 0")
    if not np.isclose(parameters.maturity, contract.maturity, rtol=0.0, atol=1e-12):
        raise ValueError("model and contract maturities must match")
    if n_paths < 2 or max_steps <= 0:
        raise ValueError("n_paths must be at least two and max_steps must be positive")
    if len(monitoring_grids) < 2 or tuple(sorted(set(monitoring_grids))) != monitoring_grids:
        raise ValueError("monitoring_grids must contain at least two increasing unique grids")
    if any(max_steps % steps != 0 for steps in (*monitoring_grids, hedge_steps)):
        raise ValueError("all monitoring and hedge grids must divide max_steps")
    if not cost_rates or cost_rates[0] != 0.0 or any(rate < 0.0 for rate in cost_rates):
        raise ValueError("cost_rates must begin at zero and be non-negative")

    continuous = black_scholes_up_and_out_call(
        spot=parameters.s0,
        strike=contract.strike,
        barrier=contract.barrier,
        time_to_maturity=contract.maturity,
        r=parameters.r,
        q=parameters.q,
        sigma=parameters.sigma,
    )
    continuous_price = float(continuous.price)
    analytic_delta = float(continuous.delta)
    quadrature_price = up_and_out_call_price_quadrature(
        s0=parameters.s0,
        strike=contract.strike,
        barrier=contract.barrier,
        maturity=contract.maturity,
        r=parameters.r,
        q=parameters.q,
        sigma=parameters.sigma,
    )
    bump = parameters.s0 * 1e-5
    price_up = black_scholes_up_and_out_call(
        spot=parameters.s0 + bump,
        strike=contract.strike,
        barrier=contract.barrier,
        time_to_maturity=contract.maturity,
        r=parameters.r,
        q=parameters.q,
        sigma=parameters.sigma,
    ).price
    price_down = black_scholes_up_and_out_call(
        spot=parameters.s0 - bump,
        strike=contract.strike,
        barrier=contract.barrier,
        time_to_maturity=contract.maturity,
        r=parameters.r,
        q=parameters.q,
        sigma=parameters.sigma,
    ).price
    finite_difference_delta = float((price_up - price_down) / (2.0 * bump))

    rng = np.random.default_rng(seed)
    fine_normals = rng.standard_normal((n_paths, max_steps), dtype=np.float64)
    monitoring_results: list[MonitoringGridResult] = []
    prior_payoff: np.ndarray | None = None
    payoff_is_pathwise_monotone = True
    hedge_spot: np.ndarray | None = None
    hedge_times: np.ndarray | None = None
    for steps in monitoring_grids:
        normals = aggregate_standard_normals(fine_normals, n_steps=steps)
        paths = simulate_exact_gbm(
            parameters, n_paths=n_paths, n_steps=steps, standard_normals=normals
        )
        payoff = up_and_out_call_payoff(paths.spot, contract)
        if prior_payoff is not None:
            payoff_is_pathwise_monotone &= bool(np.all(payoff <= prior_payoff + 1e-12))
        prior_payoff = payoff
        estimate = monte_carlo_price(
            payoff, maturity=contract.maturity, rate=parameters.r, confidence_level=0.95
        )
        alive = barrier_alive(paths.spot, barrier=contract.barrier)
        monitoring_results.append(
            MonitoringGridResult(
                steps=steps,
                price=estimate.estimate,
                standard_error=estimate.standard_error,
                knockout_rate=float(np.mean(~alive[:, -1])),
            )
        )
        if steps == hedge_steps:
            hedge_spot = paths.spot
            hedge_times = paths.times

    if hedge_spot is None or hedge_times is None:
        normals = aggregate_standard_normals(fine_normals, n_steps=hedge_steps)
        paths = simulate_exact_gbm(
            parameters, n_paths=n_paths, n_steps=hedge_steps, standard_normals=normals
        )
        hedge_spot, hedge_times = paths.spot, paths.times

    hedge_payoff = up_and_out_call_payoff(hedge_spot, contract)
    hedge = barrier_call_delta_positions(
        spot=hedge_spot,
        times=hedge_times,
        contract=contract,
        rate=parameters.r,
        dividend_yield=parameters.q,
        sigma=parameters.sigma,
    )
    alive = barrier_alive(hedge_spot, barrier=contract.barrier)
    knocked_out_before_expiry = ~alive[:, :-1]
    post_knockout_abs_hedge = np.abs(hedge[knocked_out_before_expiry])
    maximum_post_knockout_abs_hedge = (
        float(np.max(post_knockout_abs_hedge)) if post_knockout_abs_hedge.size else 0.0
    )

    no_hedge = self_financing_pnl(
        spot=hedge_spot,
        times=hedge_times,
        target_hedge=no_hedge_positions(n_paths, hedge_steps),
        initial_premium=continuous_price,
        payoff=hedge_payoff,
        rate=parameters.r,
        cost_rate=0.0,
    )
    no_hedge_standard_deviation = float(np.std(no_hedge.terminal_pnl, ddof=1))
    hedge_results: list[BarrierHedgeResult] = []
    for cost_rate in cost_rates:
        result = self_financing_pnl(
            spot=hedge_spot,
            times=hedge_times,
            target_hedge=hedge,
            initial_premium=continuous_price,
            payoff=hedge_payoff,
            rate=parameters.r,
            cost_rate=cost_rate,
        )
        centered = result.terminal_pnl - np.mean(result.terminal_pnl)
        hedge_results.append(
            BarrierHedgeResult(
                cost_rate=cost_rate,
                mean_pnl=float(np.mean(result.terminal_pnl)),
                standard_deviation=float(np.std(result.terminal_pnl, ddof=1)),
                centered_rmse=float(np.sqrt(np.mean(centered**2))),
                raw_rmse=float(np.sqrt(np.mean(result.terminal_pnl**2))),
                mean_transaction_cost=float(np.mean(result.cumulative_transaction_costs)),
            )
        )

    monitoring_prices = [result.price for result in monitoring_results]
    knockout_rates = [result.knockout_rate for result in monitoring_results]
    monitoring_converges = all(
        later <= earlier
        for earlier, later in zip(monitoring_prices, monitoring_prices[1:], strict=False)
    ) and all(
        later >= earlier for earlier, later in zip(knockout_rates, knockout_rates[1:], strict=False)
    )
    finest = monitoring_results[-1]
    continuous_below_discrete_with_tolerance = (
        continuous_price <= finest.price + 4.0 * finest.standard_error
    )
    costs_are_charged = all(
        later.mean_transaction_cost > earlier.mean_transaction_cost
        and later.mean_pnl < earlier.mean_pnl
        for earlier, later in zip(hedge_results, hedge_results[1:], strict=False)
    )
    passed = (
        abs(continuous_price - quadrature_price) <= 1e-10
        and abs(analytic_delta - finite_difference_delta) <= 1e-8
        and payoff_is_pathwise_monotone
        and monitoring_converges
        and continuous_below_discrete_with_tolerance
        and maximum_post_knockout_abs_hedge == 0.0
        and hedge_results[0].standard_deviation < no_hedge_standard_deviation
        and costs_are_charged
    )
    return PhaseTwoValidationReport(
        n_paths=n_paths,
        max_steps=max_steps,
        seed=seed,
        continuous_price=continuous_price,
        quadrature_price=quadrature_price,
        price_oracle_abs_error=abs(continuous_price - quadrature_price),
        analytic_delta=analytic_delta,
        finite_difference_delta=finite_difference_delta,
        delta_abs_error=abs(analytic_delta - finite_difference_delta),
        monitoring_results=tuple(monitoring_results),
        no_hedge_standard_deviation=no_hedge_standard_deviation,
        hedge_results=tuple(hedge_results),
        maximum_post_knockout_abs_hedge=maximum_post_knockout_abs_hedge,
        passed=passed,
    )
