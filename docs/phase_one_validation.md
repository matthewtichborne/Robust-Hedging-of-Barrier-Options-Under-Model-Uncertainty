# Phase 1 Black--Scholes validation laboratory

Status: design and tolerances frozen before the first Phase 1 result run on 2026-08-27.

## Scope

Phase 1 completes the GBM/European-call control laboratory. It validates:

1. analytic Black--Scholes price, delta, gamma, vega, theta, and rho;
2. Monte Carlo pricing with an explicit confidence interval;
3. the discounted GBM martingale;
4. self-financing Black--Scholes delta-hedging convergence;
5. proportional transaction-cost effects;
6. paired common-random-number comparisons across rebalance grids.

Barrier monitoring and all stochastic-volatility, jump, regime, and learned-policy work
remain excluded.

## Frozen smoke design

- Contract/model: `S0 = K = 100`, `T = 0.25`, `r = q = 0`, `sigma = 0.20`.
- Pseudorandom paths: 30,000.
- Fine Brownian grid: 126 steps.
- Nested hedge grids: 1, 7, 21, 63, and 126 steps.
- Cost grid: 63 steps.
- One-way cost rates: 0, 1, 5, and 10 bps.
- Seed: `20260828`, separate from the Phase 0 numerical-validation seed.
- Confidence level: 95%.
- Maximum martingale and mean-P&L deviation: four estimated standard errors.

The fine 126-step normal array is generated once. Coarser standard normals are sums of
non-overlapping fine increments divided by the square root of block size. Each grid
therefore has standard-normal increments and the same aggregate terminal Brownian
driver path by path.

## Frozen pass conditions

The experiment passes only if all of the following hold:

- the discounted terminal-spot mean is within four estimated standard errors of
  `S0 * exp(-qT)`;
- the analytic call value lies within the predeclared 95% Monte Carlo interval;
- mean zero-cost hedge P&L on every grid is within four estimated standard errors of
  zero;
- hedge P&L standard deviation decreases strictly through the frozen step grid;
- the 126-step standard deviation is less than 35% of the 7-step value;
- mean cost strictly increases and mean seller P&L strictly decreases through the
  frozen cost-rate grid;
- the paired standard error for the 126-minus-1-step P&L difference is below the
  independent-sample standard error;
- nested grids reproduce terminal spots within `1e-10` currency units.

These deterministic smoke rules are software/numerical validation criteria, not the
later research hypotheses or final statistical design.

## Dividend convention

Black--Scholes pricing and Greeks support continuous dividend yield `q`. The Phase 1
self-financing hedge experiment is deliberately restricted to `q = 0`, matching the
initial contract. The Phase 0 accounting ledger does not yet credit dividends on stock
holdings, so allowing nonzero `q` in this hedge experiment would be internally
inconsistent. The validator rejects it explicitly.

## Recorded validation run

Run on 2026-09-02 with Python 3.14.3, NumPy 2.5.2, SciPy 1.18.1, and the frozen
configuration:

| Pricing/martingale quantity | Result |
|---|---:|
| analytic call price | 3.987761 |
| Monte Carlo call price | 3.985095 |
| 95% Monte Carlo interval | [3.914792, 4.055398] |
| discounted terminal-spot mean | 100.002335 |
| martingale error | 0.040 SE |
| maximum terminal mismatch across nested grids | 1.42e-13 |

Zero-cost delta-hedge results:

| Rebalance steps | Mean P&L | P&L standard deviation | RMSE |
|---:|---:|---:|---:|
| 1 | 0.003880 | 3.015698 | 3.015650 |
| 7 | 0.003883 | 1.242865 | 1.242850 |
| 21 | 0.002348 | 0.746370 | 0.746362 |
| 63 | 0.003563 | 0.434248 | 0.434255 |
| 126 | 0.002661 | 0.309694 | 0.309701 |

The 126-step standard deviation is 24.9% of the 7-step value. The paired standard
error for the 126-minus-1-step comparison was 0.017304, below the corresponding
independent-sample value of 0.017503.

At 63 rebalances, costs behaved as specified:

| One-way cost | Mean transaction cost | Mean seller P&L | RMSE |
|---:|---:|---:|---:|
| 0 bps | 0.000000 | 0.003563 | 0.434255 |
| 1 bp | 0.035453 | -0.031890 | 0.436584 |
| 5 bps | 0.177267 | -0.173704 | 0.475486 |
| 10 bps | 0.354535 | -0.350971 | 0.576214 |

Every predeclared Phase 1 pass condition was satisfied. These are numerical control
results, not barrier-hedging or model-robustness findings.
