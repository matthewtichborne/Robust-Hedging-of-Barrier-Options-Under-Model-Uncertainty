# Phase 2 barrier validation laboratory

Status: design and tolerances frozen before the first Phase 2 result run on 2026-09-02.

## Contract and monitoring convention

The Phase 2 contract is a zero-rebate up-and-out European call with `S0 = 100`,
`K = 100`, `H = 120`, `T = 0.25`, `r = q = 0`, and `sigma = 0.20` in the GBM
validation environment.

Monitoring is discrete at every supplied simulated date, including inception and
maturity. `S_t >= H` knocks the option out. The alive state is cumulative and can never
revive. The terminal payoff is

```text
max(S_T - K, 0) * alive_T
```

After an intermediate hit, the barrier-delta target becomes zero at that date. The
Phase 0 self-financing ledger therefore sells the previous hedge immediately and
charges liquidation cost. A hit first observed at maturity is handled by the ledger's
ordinary final liquidation, while the liability is zero.

## Classical benchmark convention

The benchmark uses the continuous-monitoring Black--Scholes up-and-out call delta with
the frozen constant volatility. It is intentionally mismatched to the discretely
monitored payoff. The reported benchmark uses the continuous price as initial premium,
so its mean P&L includes this disclosed monitoring-model mismatch. Centered RMSE and
standard deviation isolate hedge dispersion.

The production price/delta closed form is independently checked against integration of
the payoff under the absorbing log-GBM transition density. Delta is also checked by a
central spot difference of the price.

## Frozen numerical design

- 30,000 pseudorandom paths;
- fine Brownian grid of 252 steps;
- nested monitoring grids of 7, 21, 63, 126, and 252 steps;
- classical hedge evaluated on 63 steps;
- one-way costs of 0 and 5 bps;
- numerical seed `20260902`, distinct from Phase 0 and Phase 1;
- 95% Monte Carlo intervals;
- no Brownian-bridge correction.

The nested grids aggregate a single fine Brownian array, so each path has the same
terminal Brownian driver and every finer monitoring grid contains all dates of the
preceding grid.

## Frozen pass conditions

The experiment passes only if:

- closed-form and killed-density quadrature prices differ by no more than `1e-10`;
- analytic and central-finite-difference deltas differ by no more than `1e-8`;
- finer monitoring produces a pathwise non-increasing payoff;
- estimated discrete price is non-increasing and knock-out rate non-decreasing over
  every nested grid;
- the continuous price is no greater than the 252-step discrete estimate plus four
  Monte Carlo standard errors;
- hedge targets are exactly zero after knock-out;
- the zero-cost barrier-delta hedge has lower P&L standard deviation than no hedge;
- adding 5-bp costs raises mean transaction cost and lowers mean seller P&L.

These are engineering validation criteria, not final research hypotheses. No
continuous-monitoring correction is applied to the discrete payoff, and no final stress
environment is generated or inspected.

## Recorded validation run

Run on 2026-09-02 with the frozen configuration:

| Continuous reference | Result |
|---|---:|
| closed-form price | 2.7421102085 |
| killed-density quadrature price | 2.7421102085 |
| absolute price difference | 8.88e-15 |
| analytic delta | 0.2373881789 |
| finite-difference delta | 0.2373881778 |
| absolute delta difference | 1.04e-09 |

Discrete-monitoring convergence on common paths:

| Monitoring steps | Price | MC standard error | Knock-out rate |
|---:|---:|---:|---:|
| 7 | 3.055677 | 0.027505 | 3.870% |
| 21 | 2.948484 | 0.026781 | 4.530% |
| 63 | 2.868000 | 0.026238 | 5.047% |
| 126 | 2.832601 | 0.026000 | 5.287% |
| 252 | 2.807225 | 0.025831 | 5.463% |

Every finer nested grid produced pathwise non-increasing payoff, lower estimated price,
and higher knock-out frequency. The 252-step discrete estimate remained above the
continuous price, as expected, with a gap of approximately 2.52 Monte Carlo standard
errors.

At the 63-step hedge grid:

| Strategy/cost | Mean P&L | P&L standard deviation | Centered RMSE | Mean cost |
|---|---:|---:|---:|---:|
| no hedge, 0 bps | — | 4.544491 | — | 0.000000 |
| barrier delta, 0 bps | -0.125542 | 1.358921 | 1.358898 | 0.000000 |
| barrier delta, 5 bps | -0.329419 | 1.416711 | 1.416688 | 0.203877 |

The negative mean at zero cost is consistent with charging the lower continuous
premium against the higher-valued discrete liability; it is not interpreted as hedge
bias. The maximum absolute target position after knock-out was exactly zero. Every
frozen Phase 2 pass condition was satisfied.
