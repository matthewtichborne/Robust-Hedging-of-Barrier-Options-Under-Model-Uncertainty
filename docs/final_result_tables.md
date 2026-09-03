# Final result tables

Generated deterministically from the immutable Phase 11 JSON artifacts. Lower CVaR is better.

## 1. Generator parameters and validation results

Context: Development validation; path/seed counts and steps appear by row. Costs and premiums are not applicable.

| Component | Paths / seeds | Steps | Evidence |
|---|---|---|---|
| GBM exact lognormal | 100,000 / 1 | 21 | Call error -0.951 SE; pass |
| Barrier BS oracle | 30,000 / 1 | 63 | Price difference 8.88e-15; pass |
| Heston QE-M | 30,000 / 1 | 21/63/252 | Martingale and Fourier checks; pass |
| Bates QE-M plus jumps | 30,000 / 1 | 63 | Poisson, martingale, Fourier checks; pass |
| Regime switching | 30,000 / 1 | 63 | Transitions, occupancy, martingale; pass |

## 2. Strategy definitions and parameter counts

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss centred by each shared payoff sample.

| Strategy | Parameters | Definition |
|---|---|---|
| No hedge | 0 | Zero stock position |
| Vanilla BS delta | 0 | Analytic European delta, sigma 20% |
| Barrier BS delta | 0 | Continuous up-and-out delta, sigma 20% |
| Ridge minimum variance | 189 | 63 date-specific linear coefficients |
| Nominal neural | 1,377 | Two 32-unit SiLU layers; variance observed |
| Robust neural | 1,377 | Equal architecture; latent variance; beta 2 |

## 3. Nominal-environment performance

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss centred by each shared payoff sample.

| Strategy | CVaR95 | RMSE | Turnover |
|---|---|---|---|
| No hedge | 11.4906 | 4.5284 | 0.0000 |
| Vanilla BS delta | 3.1294 | 2.2674 | 3.3886 |
| Continuous BS barrier delta | 7.6681 | 2.2949 | 3.1289 |
| Ridge minimum variance | 5.5234 | 1.9147 | 4.9604 |
| Nominal neural | 5.5664 | 2.6353 | 1.2986 |
| Robust neural | 6.4200 | 2.7826 | 0.8786 |

## 4. Held-out Heston performance

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss centred by each shared payoff sample.

| Strategy | Interpolation | Corners | Extrapolation |
|---|---|---|---|
| No hedge | 12.4323 | 10.3072 | 12.9857 |
| Vanilla BS delta | 6.0677 | 6.0388 | 6.9089 |
| Continuous BS barrier delta | 6.7417 | 6.6098 | 7.8897 |
| Ridge minimum variance | 6.5878 | 8.7340 | 9.1271 |
| Nominal neural | 6.8763 | 6.4334 | 7.1451 |
| Robust neural | 7.4336 | 6.6052 | 7.5894 |

## 5. Bates and regime-switching performance

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss centred by each shared payoff sample.

| Strategy | Bates mean CVaR95 | Regime mean CVaR95 |
|---|---|---|
| No hedge | 12.6659 | 11.9444 |
| Vanilla BS delta | 14.2673 | 4.9497 |
| Continuous BS barrier delta | 11.0675 | 8.7269 |
| Ridge minimum variance | 11.7544 | 8.5638 |
| Nominal neural | 9.0393 | 6.0803 |
| Robust neural | 8.4371 | 6.8409 |

## 6. Worst-environment CVaR with confidence intervals

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss centred by each shared payoff sample. CIs use 2,000 path-seed-cluster bootstrap resamples.

| Strategy | Mean CVaR95 | Worst CVaR95 | Worst 95% CI |
|---|---|---|---|
| No hedge | 12.1179 | 14.2173 | [14.2037, 14.2388] |
| Vanilla BS delta | 8.2859 | 21.1630 | [21.1340, 21.2126] |
| Continuous BS barrier delta | 8.5422 | 15.1082 | [14.9704, 15.2587] |
| Ridge minimum variance | 9.1606 | 16.5271 | [16.3734, 16.7395] |
| Nominal neural | 7.2909 | 12.7271 | [12.7079, 12.7434] |
| Robust neural | 7.4732 | 10.5461 | [10.5346, 10.5634] |

## 7. Transaction costs and turnover

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; 63 rebalances; barrier 120; hedge-only loss centred by each shared payoff sample.

| Strategy | Mean turnover | Mean cost |
|---|---|---|
| No hedge | 0.0000 | 0.0000 |
| Vanilla BS delta | 3.4567 | 0.1748 |
| Continuous BS barrier delta | 3.6661 | 0.1928 |
| Ridge minimum variance | 6.5672 | 0.3300 |
| Nominal neural | 1.3566 | 0.0679 |
| Robust neural | 0.9084 | 0.0453 |

## 8. Robustness by monitoring frequency and contract specification

Context: Final; 24 held-out environments; 3 independent seeds and 60,000 paths per environment; 5-bp one-way cost; hedge-only loss centred by each shared payoff sample.

| Barrier | Rebalances | Nominal CVaR95 | Robust CVaR95 |
|---|---|---|---|
| 115 | 21 | 7.2261 | 7.1037 |
| 115 | 63 | 7.1935 | 7.0767 |
| 120 | 21 | 7.3462 | 7.5556 |
| 120 | 63 | 7.2909 | 7.4732 |
| 130 | 21 | 8.4084 | 8.9326 |
| 130 | 63 | 8.3355 | 8.8301 |

The immutable source artifacts are `reports/final/metrics.json`, `reports/final/headline.json`, and `reports/final/paired_comparisons.json`.
