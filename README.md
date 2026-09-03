# Robust Hedging of Barrier Options Under Model Uncertainty

![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?logo=githubactions)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Research-frozen-blueviolet)

A reproducible simulation study of whether Heston-parameter randomisation reduces
worst-case barrier-option hedging risk under held-out model misspecification.

The answer is qualified but useful: the selected robust neural hedge reduced the
worst-environment 95% CVaR from **12.7271 to 10.5461** versus the same-capacity
nominal neural hedge, an absolute reduction of **2.1810 (17.1%)**. Mean-environment
CVaR increased from **7.2909 to 7.4732 (2.5%)**. The benefit was concentrated in
severe unseen Bates jump stresses; robust improved 7 of 24 environments and worsened
17. This supports a narrow worst-case result, not uniform dominance.

The study is complete at Phase 13. Phase 12 extensions were intentionally omitted so
they cannot blur the frozen core result.

## Primary final result

The primary specification is a zero-rebate up-and-out call with spot and strike 100,
barrier 120, maturity 0.25 years, 63 rebalances, and 5-bp one-way proportional costs.
Each strategy is evaluated on identical paths in 24 untouched environments, with
three independent 20,000-path populations per environment. Lower CVaR is better.

| Strategy | Mean environment CVaR95 | Worst CVaR95 | Worst 95% cluster CI |
|---|---:|---:|---:|
| No hedge | 12.1179 | 14.2173 | [14.2037, 14.2388] |
| Vanilla BS delta | 8.2859 | 21.1630 | [21.1340, 21.2126] |
| Continuous BS barrier delta | 8.5422 | 15.1082 | [14.9704, 15.2587] |
| Frozen ridge minimum variance | 9.1606 | 16.5271 | [16.3734, 16.7395] |
| Fixed nominal neural | **7.2909** | 12.7271 | [12.7079, 12.7434] |
| Selected robust neural | 7.4732 | **10.5461** | [10.5346, 10.5634] |

Intervals use 2,000 path-seed-cluster bootstrap resamples and are coarse because
there are three independent seed clusters. The primary loss is hedge-only P&L centred
within each shared payoff sample. A separately reported secondary metric adds one
common nominal-Heston premium.

## Research architecture

![Frozen research and evaluation architecture](docs/architecture.svg)

The final suite was generated only after the question, accounting, strategies,
training environments, objectives, costs, contracts, metrics, inference, and seeds
were frozen. No policy was retuned after final access.

## What is implemented

- Exact-lognormal NumPy GBM with analytic Black--Scholes controls.
- Discrete up-and-out monitoring and an independent continuous barrier-price oracle.
- Self-financing stock/cash accounting with initial, rebalance, knock-out, and final
  liquidation costs.
- Full-truncation Euler and martingale-corrected Andersen QE Heston simulation.
- Drift-compensated Bates jumps with an independent Fourier call reference.
- Two-state regime-switching volatility with transition and occupancy diagnostics.
- No-hedge, vanilla delta, barrier delta, and ridge minimum-variance benchmarks.
- Equal-capacity nominal and distributionally trained neural hedges with direct CVaR
  optimisation and deterministic checkpoints.
- Bounded development, one-time confirmation, immutable final-manifest generation,
  one-time final evaluation, and paired seed-cluster inference.
- Deterministic report generation from hash-verified final JSON artifacts.

## Reproduce

Python 3.12 or newer and a LaTeX installation with `latexmk` are required for the
paper. The simulation and test workflow is CPU-only.

```bash
uv sync --extra dev
make test
make lint
make typecheck
make reproduce-smoke
make paper
```

`make reproduce-smoke` reruns the disclosed validation and development checks. It
does not reopen the one-time confirmation or final suite. `make paper` verifies the
committed final-output hashes, regenerates all eight core tables and publication
figures, and writes `output/pdf/robust_barrier_hedging_report.pdf`.

Individual validation commands are also available:

```bash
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

The one-time commands `confirm-phase-nine`, `generate-final-manifest`, and
`run-final-evaluation` now refuse accidental reuse or require explicit unlocks. Their
audited outputs are committed.

## Evidence map

- [Research paper](output/pdf/robust_barrier_hedging_report.pdf): formal methods,
  results, figures, limitations, appendices, and reproduction instructions.
- [Final result tables](docs/final_result_tables.md): all eight core tables generated
  from immutable final artifacts.
- [Final results](docs/phase_eleven_results.md): concise primary interpretation and
  conditional results.
- [Validation summary](docs/validation_summary.md): cross-phase numerical evidence and
  links to exact tolerance reports.
- [Research freeze](docs/research_freeze.md): the complete design frozen before final
  manifest generation.
- [Accounting specification](docs/pnl_accounting.md): normative self-financing and
  transaction-cost equations.
- [Limitations](docs/limitations.md): explicit claim boundary.
- [CV bullet evidence](docs/cv_bullets.md): traceable wording and denominators for job
  applications.
- `reports/final/metrics.json`: 3,456 complete final metric rows.
- `reports/final/paired_comparisons.json`: 120 paired final comparisons.
- `reports/final/final_access.json`: run, commit, configuration, checkpoint, and output
  hashes.

## Repository map

```text
src/robust_hedging/   Models, pricing, hedges, policies, training, evaluation, reporting
tests/                Unit, numerical, accounting, and report regression tests
configs/              Development, confirmation, freeze, and final manifests
artifacts/            Frozen coefficients and neural checkpoints
reports/              Audited machine-readable experiment outputs
docs/                 Specifications, phase evidence, tables, limitations, CV source
paper/                LaTeX source, bibliography, generated figures and tables
output/pdf/            Built research paper
scripts/              CPU reproduction workflow
```

## Claim boundary

These are synthetic risk-neutral simulation results, not historical returns, a market
calibration, a trading recommendation, or evidence of profitable option selling. A
finite stress suite cannot prove robustness to all dynamics. Market impact, discrete
bid-ask behaviour, liquidity constraints, noisy variance filtering, and continuous
barrier monitoring are outside the frozen core study.

Released as `v1.0.0` under the MIT License.
