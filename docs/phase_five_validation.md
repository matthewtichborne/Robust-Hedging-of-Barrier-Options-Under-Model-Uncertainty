# Phase 5 transparent minimum-variance benchmark

This specification and its pass criteria were frozen before the formal seeded benchmark
run. It uses disclosed development environments only. The final stress suite remains
uncreated and uninspected.

## Estimator

At each rebalance date, the fit uses only the current variance and the frozen
Black--Scholes continuous-barrier delta (`sigma = 0.20`) plus an intercept. The barrier
delta is itself a deterministic function of current spot, time, contract terms, and
the alive history, so it compactly encodes moneyness and barrier proximity without
including redundant collinear features. Separate coefficients at each of 63 dates
encode time.

For alive training paths at date `i`, discounted terminal barrier liability divided by
`S0` is regressed on the current feature vector and its interaction with the one-step
discounted spot increment divided by `S0`. The interaction coefficients define the
local minimum-variance hedge. Ridge penalises all coefficients except the continuation
intercept. Positions are clipped to `[-2, 2]` for every strategy and forced to zero
after knock-out.

The four frozen ridge candidates are `1e-8`, `1e-6`, `1e-4`, and `1e-2`. Selection
minimises zero-cost P&L standard deviation on independent nominal-development paths.
No Bates or regime path is used for fitting or selection.

## Data separation

- Fit: 20,000 nominal Heston paths, seed 20260906.
- Ridge selection: 10,000 independent nominal Heston paths, seed 20260907.
- Coefficient stability: an independent 20,000-path refit, seed 20260908.
- Evaluation: 20,000 paths per disclosed environment with seeds 20260920–20260924.

All four strategies receive the identical path and payoff arrays within an environment:
no hedge, vanilla Black--Scholes delta, barrier Black--Scholes delta, and the fitted
minimum-variance hedge. Evaluation uses the nominal Heston environment, one disclosed
in-range Heston variation, one disclosed Heston corner, the Phase 4 Bates environment,
and the Phase 4 regime environment. Costs are 0 and 5 bps.

The benchmark reports centred P&L standard deviation and RMSE, centred-loss empirical
95% CVaR, mean transaction cost, and mean total absolute turnover. It deliberately
does not claim a fair total seller value: Phase 5 compares hedge-only dispersion, so a
common zero premium is used and P&L is centred within each shared evaluation population.

## Frozen exit checks

The phase passes only if:

- every fit, selection, stability, and evaluation seed is distinct;
- the independent-refit coefficient relative L2 difference is at most 0.50;
- the two fitted hedges, evaluated on the same selection states, have relative RMSE at
  most 0.20 and correlation at least 0.95;
- every strategy position is exactly zero after knock-out;
- all benchmark metrics are finite and all strategies share one evaluation population
  per environment;
- on nominal zero-cost evaluation paths, the minimum-variance hedge has lower P&L
  standard deviation than both no hedge and the naive vanilla delta.

Beating the continuous-barrier delta in every development environment is not a pass
condition. The complete table is retained to expose failures and trade-offs.

## Frozen results

The formal run passed on 2026-09-02. Ridge-selection P&L standard deviations were
`1.908794`, `1.904042`, `2.829854`, and `4.494026` in candidate order, selecting
`alpha = 1e-6`.

The independent-refit coefficient relative L2 difference was `0.336996`. On common
selection states, hedge relative RMSE was `0.141640` and correlation was `0.959477`.
All seeds were disjoint and the maximum post-knock-out position was exactly zero.

The complete benchmark follows. `Cost` is the proportional one-way rate; `SD` and
`CVaR95` use centred hedge-only P&L/loss in currency units. Each row uses 20,000 paths
and 63 dates.

| Environment | Strategy | Cost | SD | CVaR95 | Mean cost | Turnover |
|---|---|---:|---:|---:|---:|---:|
| nominal_heston | no_hedge | 0.0000 | 4.5161 | 11.4679 | 0.0000 | 0.0000 |
| nominal_heston | no_hedge | 0.0005 | 4.5161 | 11.4679 | 0.0000 | 0.0000 |
| nominal_heston | vanilla_delta | 0.0000 | 2.1862 | 2.9348 | 0.0000 | 3.3992 |
| nominal_heston | vanilla_delta | 0.0005 | 2.1947 | 3.0167 | 0.1715 | 3.3992 |
| nominal_heston | barrier_delta | 0.0000 | 2.2737 | 7.3926 | 0.0000 | 3.1332 |
| nominal_heston | barrier_delta | 0.0005 | 2.3214 | 7.5877 | 0.1623 | 3.1332 |
| nominal_heston | minimum_variance | 0.0000 | 1.8819 | 5.0742 | 0.0000 | 4.9673 |
| nominal_heston | minimum_variance | 0.0005 | 1.9126 | 5.2818 | 0.2529 | 4.9673 |
| heston_in_range | no_hedge | 0.0000 | 4.4376 | 12.0859 | 0.0000 | 0.0000 |
| heston_in_range | no_hedge | 0.0005 | 4.4376 | 12.0859 | 0.0000 | 0.0000 |
| heston_in_range | vanilla_delta | 0.0000 | 2.9477 | 2.4111 | 0.0000 | 3.3829 |
| heston_in_range | vanilla_delta | 0.0005 | 2.9529 | 2.4792 | 0.1707 | 3.3829 |
| heston_in_range | barrier_delta | 0.0000 | 1.7531 | 5.4775 | 0.0000 | 3.2213 |
| heston_in_range | barrier_delta | 0.0005 | 1.8040 | 5.7292 | 0.1674 | 3.2213 |
| heston_in_range | minimum_variance | 0.0000 | 1.7618 | 4.2888 | 0.0000 | 5.1418 |
| heston_in_range | minimum_variance | 0.0005 | 1.7639 | 4.3942 | 0.2615 | 5.1418 |
| heston_corner | no_hedge | 0.0000 | 5.2371 | 11.3612 | 0.0000 | 0.0000 |
| heston_corner | no_hedge | 0.0005 | 5.2371 | 11.3612 | 0.0000 | 0.0000 |
| heston_corner | vanilla_delta | 0.0000 | 3.0559 | 5.4801 | 0.0000 | 3.6727 |
| heston_corner | vanilla_delta | 0.0005 | 3.0804 | 5.6063 | 0.1856 | 3.6727 |
| heston_corner | barrier_delta | 0.0000 | 3.1910 | 9.3116 | 0.0000 | 3.7073 |
| heston_corner | barrier_delta | 0.0005 | 3.2182 | 9.4633 | 0.1938 | 3.7073 |
| heston_corner | minimum_variance | 0.0000 | 5.1938 | 9.5498 | 0.0000 | 8.2513 |
| heston_corner | minimum_variance | 0.0005 | 5.1956 | 9.8079 | 0.4029 | 8.2513 |
| development_bates | no_hedge | 0.0000 | 4.9578 | 12.1091 | 0.0000 | 0.0000 |
| development_bates | no_hedge | 0.0005 | 4.9578 | 12.1091 | 0.0000 | 0.0000 |
| development_bates | vanilla_delta | 0.0000 | 4.2901 | 9.0038 | 0.0000 | 3.3397 |
| development_bates | vanilla_delta | 0.0005 | 4.2905 | 8.9722 | 0.1689 | 3.3397 |
| development_bates | barrier_delta | 0.0000 | 3.5458 | 9.9017 | 0.0000 | 3.3052 |
| development_bates | barrier_delta | 0.0005 | 3.5756 | 10.0598 | 0.1728 | 3.3052 |
| development_bates | minimum_variance | 0.0000 | 3.3558 | 8.4891 | 0.0000 | 5.2001 |
| development_bates | minimum_variance | 0.0005 | 3.3739 | 8.6215 | 0.2655 | 5.2001 |
| development_regime | no_hedge | 0.0000 | 4.1830 | 11.4890 | 0.0000 | 0.0000 |
| development_regime | no_hedge | 0.0005 | 4.1830 | 11.4890 | 0.0000 | 0.0000 |
| development_regime | vanilla_delta | 0.0000 | 2.9955 | 4.4586 | 0.0000 | 3.2425 |
| development_regime | vanilla_delta | 0.0005 | 3.0049 | 4.5509 | 0.1636 | 3.2425 |
| development_regime | barrier_delta | 0.0000 | 2.0737 | 6.2772 | 0.0000 | 2.9635 |
| development_regime | barrier_delta | 0.0005 | 2.1106 | 6.4733 | 0.1534 | 2.9635 |
| development_regime | minimum_variance | 0.0000 | 2.1171 | 5.4843 | 0.0000 | 5.4331 |
| development_regime | minimum_variance | 0.0005 | 2.1444 | 5.6591 | 0.2744 | 5.4331 |

The result is deliberately mixed. On nominal zero-cost paths the minimum-variance
hedge reduced P&L standard deviation to `1.8819`, versus `4.5161` unhedged, `2.1862`
for vanilla delta, and `2.2737` for barrier delta. It also produced the highest nominal
turnover (`4.9673`). In the disclosed Heston corner its standard deviation deteriorated
to `5.1938`, close to the unhedged `5.2371`, with turnover `8.2513`. This is evidence
of limited extrapolation by a nominally fitted statistical hedge, not a robustness win.
