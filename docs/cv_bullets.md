# CV bullet source and evidence

Use these bullets only with the scope qualifiers and denominators retained. Release:
`v1.0.0`.

## Suggested bullets

- Built and numerically validated a Python/PyTorch Monte Carlo laboratory for
  up-and-out barrier hedging across GBM, Heston, Bates jump-diffusion, and
  regime-switching models, with independent analytic, quadrature, Fourier,
  martingale, limiting-case, and self-financing accounting checks.
- Trained equal-capacity nominal and Heston-randomised neural hedges under proportional
  transaction costs; in a frozen simulated suite, the robust policy reduced
  worst-environment 95% CVaR by **17.1%** versus nominal training while increasing
  mean-environment CVaR by **2.5%**.
- Designed leakage-controlled paired experiments across **24 untouched environments
  and 1.44 million paths per strategy in the primary specification** (60,000 paths
  per environment), with common random numbers and seed-cluster bootstrap confidence
  intervals.

## Evidence ledger

| Claim | Required context | Evidence |
|---|---|---|
| 17.1% worst-CVaR reduction | Robust 10.5461 vs nominal 12.7271; barrier 120; 63 rebalances; 5-bp cost | `reports/final/headline.json`, final Table 6 |
| 2.5% mean-CVaR increase | Robust 7.4732 vs nominal 7.2909; same primary context | `reports/final/headline.json`, final Table 6 |
| 24 untouched environments | 13 Heston, 7 Bates, 4 regime; generated only after freeze | `configs/final_stress_manifest.yaml`, Phase 10 report |
| 60,000 paths/environment | 3 independent seeds x 20,000 paths | `configs/final_experiment.yaml`, final metrics |
| 1.44 million paths/strategy | 24 environments x 60,000 paths in the primary contract/frequency/cost slice | `reports/final/metrics.json` experiment dimensions |
| Equal-capacity neural comparison | Both policies have 1,377 parameters and matched training path-presentation budgets | Phase 7 and Phase 9 reports |
| Unseen jump evidence | Bates/regime excluded from training; gain concentrated in high-intensity and negative-jump Bates categories | Research freeze and final model-family table |

Do not describe these results as historical returns, live trading performance, a
universal robustness guarantee, or evidence that option selling is profitable.
