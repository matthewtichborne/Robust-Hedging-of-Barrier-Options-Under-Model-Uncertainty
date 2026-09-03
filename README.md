# Robust Hedging of Barrier Options Under Model Uncertainty

This repository is a reproducible simulation study of whether training across a
controlled distribution of stochastic-volatility environments reduces worst-case
hedging loss and 95% CVaR under model misspecification.

## Current status: Phase 11 complete

The repository currently contains the research/accounting foundation and the complete
GBM/Black--Scholes validation laboratory:

- the frozen research question and Phase 0 scope;
- an exact-lognormal NumPy GBM simulator with injectable random drivers;
- a European call payoff and minimal scalar Black--Scholes price oracle;
- a no-hedge benchmark;
- vectorised analytic Black--Scholes Greeks;
- Monte Carlo price estimates with confidence intervals;
- a self-financing vanilla-call delta hedge;
- nested common-random-number convergence and transaction-cost experiments;
- discrete up-and-out monitoring, payoff, and absorbing alive state;
- continuous Black--Scholes up-and-out price/delta with an independent quadrature
  oracle;
- a classical barrier-delta hedge with immediate post-knockout liquidation;
- projected full-truncation Euler and martingale-corrected Andersen QE Heston
  simulators;
- an independent semi-analytic Heston European-call pricer;
- a drift-compensated Bates generator with exact aggregate normal log jumps and an
  independent Fourier call reference;
- a jump-free two-state Markov regime-switching volatility generator with latent-state
  diagnostics;
- a transparent per-date ridge minimum-variance barrier hedge with strict fit,
  selection, stability, and evaluation seed separation;
- a bounded shared feed-forward nominal hedge trained directly on differentiable
  self-financing 95% CVaR, with deterministic checkpoints and multi-seed validation;
- an equal-capacity, equal-path-budget Heston-parameter-randomized policy using a
  smooth worst-environment CVaR objective;
- a bounded ten-trial, one-factor-at-a-time development study covering architecture,
  policy form, variance observability, robust temperature, optimisation, cost
  assumption, and rebalance frequency, with every outcome retained;
- a one-time audited confirmation across new Heston, Bates, regime, cost, and
  frequency scenarios, followed by an immutable selected checkpoint and complete
  research freeze;
- an immutable 24-environment final stress manifest generated after the research
  freeze, with explicit access control and no path or policy evaluation;
- a one-time audited final evaluation with 3,456 complete metric rows, paired
  seed-cluster intervals, cost/turnover analysis, and barrier/knockout conditionals;
- explicit self-financing stock/cash accounting;
- proportional costs on initial establishment, rebalances, and liquidation;
- deterministic accounting fixtures and a reproducible GBM/vanilla smoke validation.

The selected robust checkpoint is based on the single disclosed confirmation run. The
final evaluation is complete and immutable; no post-final tuning is permitted.

## Set up

Python 3.12 or newer is required.

```bash
uv sync --extra dev
```

Dependencies are pinned in `uv.lock`. If `uv` is unavailable, the equivalent fallback
is `python3.12 -m venv .venv` followed by
`.venv/bin/python -m pip install -e '.[dev]'`.

## Reproduce through Phase 11

```bash
make test
make lint
make typecheck
make validate-gbm
make validate-phase-one
make validate-phase-two
make validate-heston
make validate-bates
make validate-regime
make validate-minimum-variance
make validate-nominal-neural
make validate-robust-neural
make run-development-study
```

Or run the complete CPU-only check:

```bash
make reproduce-smoke
```

The frozen smoke inputs are recorded in `configs/smoke.yaml`; each CLI command receives
the same values explicitly while a validated general configuration loader remains out
of scope for these incremental phases.

The one-time Phase 9 confirmation is deliberately excluded from the repeatable smoke
workflow. Its complete audited output and checkpoints are committed; rerunning
`confirm-phase-nine` is refused to preserve the holdout boundary.
Phase 10 manifest generation is likewise one-time and excluded; deterministic
alternate-seed generator tests and the committed audit provide repeatable validation.
The Phase 11 final access is also excluded. Its complete hashed outputs are committed,
while alternate-seed end-to-end tests validate the evaluation schema.

## Methodology

- [`docs/research_design.md`](docs/research_design.md) states the question, hypotheses,
  scope, and leakage boundary.
- [`docs/mathematical_specification.md`](docs/mathematical_specification.md) specifies
  the exact GBM transition and analytic reference.
- [`docs/pnl_accounting.md`](docs/pnl_accounting.md) is the normative accounting
  convention and maps each equation to the code.
- [`docs/simulator_validation.md`](docs/simulator_validation.md) records numerical
  checks and tolerances.
- [`docs/phase_one_validation.md`](docs/phase_one_validation.md) freezes and reports the
  Black--Scholes control laboratory.
- [`docs/phase_two_validation.md`](docs/phase_two_validation.md) freezes the barrier
  contract, classical benchmark, monitoring-convergence checks, and verified results.
- [`docs/phase_three_validation.md`](docs/phase_three_validation.md) freezes and reports
  Heston Euler/QE, martingale, moment, refinement, and semi-analytic price validation.
- [`docs/phase_four_validation.md`](docs/phase_four_validation.md) freezes and reports
  Bates jump and regime-switching transition, martingale, limiting-case, and fixture
  validation.
- [`docs/phase_five_validation.md`](docs/phase_five_validation.md) freezes and reports
  ridge selection, leakage controls, coefficient stability, and the complete disclosed
  development benchmark table.
- [`docs/phase_six_validation.md`](docs/phase_six_validation.md) freezes and reports the
  causal neural state, CVaR training diagnostics, checkpoint tests, and multi-seed
  development comparison.
- [`docs/phase_seven_validation.md`](docs/phase_seven_validation.md) freezes and reports
  Heston environment sampling, equal-compute robust training, and paired development
  comparisons.
- [`docs/phase_eight_validation.md`](docs/phase_eight_validation.md) freezes and reports
  the complete bounded development grid and its marginal selections.
- [`docs/phase_nine_validation.md`](docs/phase_nine_validation.md) reports the audited
  one-time confirmation and selected checkpoint.
- [`docs/research_freeze.md`](docs/research_freeze.md) and
  [`configs/final_experiment.yaml`](configs/final_experiment.yaml) freeze the complete
  downstream research design before final-suite generation.
- [`docs/phase_ten_validation.md`](docs/phase_ten_validation.md) records immutable
  manifest generation and structural validation without policy evaluation.
- [`docs/phase_eleven_results.md`](docs/phase_eleven_results.md) reports the frozen
  final frontier, paired comparisons, costs, turnover, and conditional results.
- [`docs/decision_log.md`](docs/decision_log.md) records methodological decisions.

The project is a synthetic research experiment, not a historical or live-trading claim.
