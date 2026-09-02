# Phase 3 Heston validation laboratory

Status: schemes, parameters, seeds, and tolerances frozen before the first Phase 3
result run on 2026-09-02.

## Provisional nominal environment

The engineering reference is `S0 = K = 100`, `T = 0.25`, `r = q = 0`, `v0 = 0.04`,
`kappa = 2.0`, `theta = 0.04`, `xi = 0.50`, and `rho = -0.70`. Its Feller ratio is
`2*kappa*theta/xi^2 = 0.64`, so it deliberately exercises a Feller-violating case.
These are not frozen final research parameters.

## Simulation schemes

The debugging reference is log-spot Euler with full truncation in drift/diffusion and
projection of each stored next variance to zero. Projection bias is acknowledged; this
scheme is retained only as a transparent reference.

The production simulator uses Andersen's quadratic-exponential variance transition
with `psi_c = 1.5`. The low-psi branch is a scaled non-central chi-square
approximation; the high-psi branch is a point mass at zero plus an exponential tail.
Spot uses the QE integrated-variance coefficients and a conditional log-moment
correction that enforces the one-step martingale whenever its moment exists.

When `xi = 0`, both simulators use the exact mean-reverting deterministic variance and
its exact time integral rather than dividing by `xi` or applying QE branches. Because
the variance Brownian motion disappears in this limit, both schemes use the independent
spot-normal stream and ignore `rho`.

## Independent price reference

European calls are priced by numerical integration of the Heston characteristic
function using the `P1/P2` representation. This code does not call either simulator.
The stable square-root branch has non-negative real part. At `xi = 0`, the pricer
reduces to Black--Scholes with the exact average integrated variance.

## Frozen numerical design

- 30,000 paths and fine driver grid of 252 steps;
- refinements at 21, 63, and 252 steps;
- seed `20260903`, distinct from prior phases;
- common normal drivers between QE and Euler at each grid;
- fine normals aggregated for coarser grids; one independent uniform retained per
  coarse block for the QE exponential branch;
- semi-analytic integration limit 250 and absolute/relative tolerance `1e-9`;
- deterministic limit checked at 63 steps.

## Frozen pass conditions

The experiment passes only if:

- empirical Brownian correlation is within `0.002` of `rho`;
- both schemes produce non-negative stored variance;
- finest-grid QE and Euler European prices are each within four Monte Carlo standard
  errors of the independent semi-analytic price;
- finest-grid discounted-spot means are each within four standard errors of the
  risk-neutral martingale target;
- finest-grid terminal variance means are each within four standard errors of the CIR
  conditional mean;
- the finest price error for each scheme is no worse than its 21-step error plus two
  21-step Monte Carlo standard errors;
- the absolute paired QE-minus-Euler price difference decreases at every refinement
  and is within four paired standard errors of zero on the finest grid;
- the `xi = 0` Monte Carlo price is within four standard errors of its exact
  deterministic-variance price;
- the complete deterministic variance path agrees with its analytic trajectory within
  `1e-12`.

The report also records paired QE-minus-Euler call differences at every refinement.
These criteria validate implementation; they do not select final model parameters or
constitute strategy-performance evidence.

The initial implementation used cutoff 150, but a pre-acceptance stability test found
a `6.1e-7` difference from cutoff 200. The cutoff was therefore corrected to 250 before
Phase 3 results were accepted; cutoffs 250 and 300 agree within `5.3e-11`.

Before final acceptance, the refinement criterion was also tightened to require direct
paired QE/Euler convergence, and a degenerate `v0 = theta = 0` absorbing-variance test
was added. Both changes make the checks stricter and do not alter the frozen stochastic
parameters, seed, or path count.

## Recorded validation run

Run on 2026-09-02 with the frozen configuration and corrected Fourier cutoff:

| Reference/driver quantity | Result |
|---|---:|
| semi-analytic European call price | 3.773262028 |
| target Brownian correlation | -0.700000 |
| empirical Brownian correlation | -0.699991 |
| theoretical terminal variance mean | 0.040000 |
| Feller ratio | 0.64 |

Time-step refinement results:

| Steps | QE price | QE error | QE martingale error | QE mean variance | Euler price | Euler error | Euler martingale error | Euler mean variance |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 21 | 3.724823 | -0.048439 | -2.091 SE | 0.040368 | 3.740742 | -0.032520 | -2.022 SE | 0.040656 |
| 63 | 3.725634 | -0.047628 | -2.073 SE | 0.040361 | 3.734075 | -0.039187 | -1.983 SE | 0.040455 |
| 252 | 3.723916 | -0.049346 | -2.101 SE | 0.040362 | 3.725653 | -0.047609 | -2.085 SE | 0.040395 |

The persistent negative price errors are common Monte Carlo sampling variation: each
is below two standard errors from the independent price, and the discounted-spot means
show the corresponding roughly two-standard-error negative fluctuation. Paired
QE-minus-Euler differences isolate discretisation more clearly:

| Steps | Paired price difference | Paired standard error |
|---:|---:|---:|
| 21 | -0.015920 | 0.003996 |
| 63 | -0.008441 | 0.002348 |
| 252 | -0.001737 | 0.001187 |

The absolute paired difference decreases at every refinement and is 1.46 paired
standard errors from zero at 252 steps. Both schemes stored a minimum variance of
exactly zero and never a negative value.

In the `xi = 0` limit, the exact price was 3.987761 versus Monte Carlo 3.951084 with
standard error 0.035675. The maximum deterministic variance-path error was exactly
zero. Every strengthened Phase 3 pass condition was satisfied.
