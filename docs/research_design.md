# Research design

Status: Phase 0 research question and scope frozen on 2026-08-27.

## Primary question

> Does training a hedging policy across a distribution of plausible
> stochastic-volatility environments reduce worst-case hedging loss and 95% CVaR
> when the true dynamics differ from the training model?

This wording is frozen from the implementation plan. Phase 0 does not attempt to answer
the question; it establishes an independently testable numerical and accounting base.

## Primary derivative and control

The eventual primary derivative is a zero-rebate, discretely monitored up-and-out
European call. The control is a European vanilla call with the same initial spot,
strike, and maturity. The hedge instruments are underlying shares and a cash account.

Initial engineering defaults are `S0 = 100`, `K = 100`, `H = 120`, `T = 0.25`,
`r = 0`, and `q = 0`. These are not final research parameters.

## Frozen Phase 0 scope

Included:

1. package and test scaffold;
2. exact risk-neutral GBM transitions;
3. European call payoff and a minimal Black--Scholes price oracle;
4. no-hedge positions;
5. recursive self-financing P&L;
6. one-way proportional transaction costs;
7. deterministic sign, rebalance, interest, liquidation, and reconciliation tests;
8. a seeded GBM terminal-moment and vanilla-price smoke experiment.

Excluded until later phases:

- delta-hedging convergence and full Black--Scholes Greeks (Phase 1);
- barrier monitoring and barrier delta (Phase 2);
- Heston (Phase 3);
- Bates and regime switching (Phase 4);
- statistical or learned policies (Phases 5--7);
- confirmation, full research freeze, or any final stress manifest (Phases 9--11).

## Research integrity boundary

The final stress suite does not exist in this repository. No final environment
parameters may be generated, opened, or used until the full experimental design,
training distributions, policy architecture, objectives, transaction-cost scenarios,
statistical tests, deterministic seeds, and checkpoint selection rule are frozen in
the later `docs/research_freeze.md` and machine-readable final configuration.

All later strategy comparisons must use identical simulated paths within each
environment. Training, confirmation, final evaluation, and numerical-validation seeds
must remain separate. Synthetic results must never be described as historical results.
