# Decision log

## 2026-08-27 — Phase 0 boundary

- Adopted the implementation plan as the source of truth.
- Froze only the research question and Phase 0 scope. The full experimental freeze is
  intentionally deferred until Phase 9.
- Did not create or inspect a final stress-suite manifest.
- Excluded Heston, Bates, regime switching, barrier logic, and learned policies.

## 2026-08-27 — Independent numerical reference

- Chose NumPy for the exact GBM reference so later PyTorch generators can be checked
  against an implementation with an independent execution path.
- Used exact lognormal transitions, not Euler steps.
- Allowed explicit injected normal draws to support hand fixtures and later common
  random numbers.
- Added only the scalar Black--Scholes call price needed to validate the Phase 0
  vanilla experiment. Greeks and delta hedging remain Phase 1 work.

## 2026-08-27 — Accounting convention

- Represented a strategy by target underlying holdings at the start of each interval.
- Charged one-way proportional costs on initial establishment, every target change,
  and final liquidation.
- Used continuous cash compounding at the configured constant risk-free rate.
- Defined positive P&L from the short option seller's perspective and loss as its
  negative.
- Kept a full ledger and made the collapsed P&L identity a runtime invariant.

## 2026-08-27 — Tooling

- Declared Python 3.12+ and a small Phase 0 dependency surface: NumPy plus pytest,
  Ruff, and mypy for development.
- Generated `uv.lock` so the declared environment can be reproduced exactly.
- Kept smoke parameters in YAML for continuity with the planned repository, while
  passing them explicitly to the CLI until the validated configuration layer is built.

## 2026-08-27 — Phase 0 validation result

- Ran the complete CPU workflow under Python 3.14.3.
- All 20 unit, deterministic accounting, and numerical tests passed.
- Ruff reported no issues after one import-order correction.
- Mypy strict mode reported no issues across 14 source files.
- The seeded 100,000-path GBM/vanilla experiment passed its frozen mean, variance,
  and price tolerances. Exact observed values are recorded in
  `docs/simulator_validation.md`.

## 2026-08-27 — Phase 1 design freeze

- Chose analytic vectorised Black--Scholes Greeks with SciPy's stable normal CDF and an
  independent scalar price path retained for regression checks.
- Defined vega and rho per unit parameter and theta as the calendar-time derivative.
- Used asymptotic two-sided normal confidence intervals with sample standard errors for
  transparent Monte Carlo pricing.
- Coupled all hedge grids by aggregating one 126-step Brownian driver, ensuring paired
  pathwise comparisons and effectively identical terminal spots.
- Froze grids, seed, costs, and pass criteria in `docs/phase_one_validation.md` before
  running the Phase 1 result command.
- Restricted the self-financing validation to `q = 0` rather than silently omitting
  dividend cash flows.

## 2026-09-02 — Phase 1 validation result

- The locked workflow passed all unit, accounting, analytic, and numerical checks.
- Analytic delta, gamma, vega, theta, and rho matched fixed reference values and
  central finite differences.
- The frozen Monte Carlo interval covered the analytic call value, and the discounted
  spot satisfied the martingale tolerance.
- Zero-cost delta-hedge dispersion decreased strictly over all five rebalance grids.
- Transaction costs increased and mean seller P&L decreased monotonically over the
  frozen 0/1/5/10-bp cost grid.
- Exact outputs are recorded in `docs/phase_one_validation.md`; no barrier, Heston,
  Bates, regime, neural, confirmation, or final-suite work was performed.
