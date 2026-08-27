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
