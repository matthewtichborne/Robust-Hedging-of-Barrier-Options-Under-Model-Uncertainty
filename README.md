# Robust Hedging of Barrier Options Under Model Uncertainty

This repository is a reproducible simulation study of whether training across a
controlled distribution of stochastic-volatility environments reduces worst-case
hedging loss and 95% CVaR under model misspecification.

## Current status: Phase 0 complete

The repository currently contains only the research/accounting foundation:

- the frozen research question and Phase 0 scope;
- an exact-lognormal NumPy GBM simulator with injectable random drivers;
- a European call payoff and minimal scalar Black--Scholes price oracle;
- a no-hedge benchmark;
- explicit self-financing stock/cash accounting;
- proportional costs on initial establishment, rebalances, and liquidation;
- deterministic accounting fixtures and a reproducible GBM/vanilla smoke validation.

Heston, Bates, regime switching, barrier logic, delta hedging, and neural policies are
intentionally not implemented. The final stress suite has not been created or inspected.

## Set up

Python 3.12 or newer is required.

```bash
uv sync --extra dev
```

Dependencies are pinned in `uv.lock`. If `uv` is unavailable, the equivalent fallback
is `python3.12 -m venv .venv` followed by
`.venv/bin/python -m pip install -e '.[dev]'`.

## Reproduce Phase 0

```bash
make test
make lint
make typecheck
make validate-gbm
```

Or run the complete CPU-only check:

```bash
make reproduce-smoke
```

The frozen smoke inputs are recorded in `configs/smoke.yaml`; the CLI receives the
same values explicitly so Phase 0 does not yet need a configuration framework.

## Methodology

- [`docs/research_design.md`](docs/research_design.md) states the question, hypotheses,
  scope, and leakage boundary.
- [`docs/mathematical_specification.md`](docs/mathematical_specification.md) specifies
  the exact GBM transition and analytic reference.
- [`docs/pnl_accounting.md`](docs/pnl_accounting.md) is the normative accounting
  convention and maps each equation to the code.
- [`docs/simulator_validation.md`](docs/simulator_validation.md) records numerical
  checks and tolerances.
- [`docs/decision_log.md`](docs/decision_log.md) records methodological decisions.

The project is a synthetic research experiment, not a historical or live-trading claim.
