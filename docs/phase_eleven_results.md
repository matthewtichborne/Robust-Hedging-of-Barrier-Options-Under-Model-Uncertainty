# Phase 11 final evaluation

The frozen final suite was unlocked exactly once at clean commit
`8a04e3db0c58048c816ccc2463a8089b9da78512`. The manifest and selected-checkpoint
hashes matched the research freeze before any path was generated. All six strategies
used identical paths within each environment, path seed, frequency, and contract.

The complete artifacts contain 3,456 metric rows and 120 paired comparisons. Each
row averages three independent 20,000-path populations. Confidence intervals use
2,000 paired path-seed-cluster bootstrap resamples. With only three clusters these
intervals have coarse resolution; they quantify between-seed variation, not every
source of model uncertainty.

## Primary result

The primary specification is barrier 120, 63 rebalances, 5-bp one-way costs, centred
hedge-only loss, and 24 final environments. Lower CVaR is better.

| Strategy | Mean environment CVaR95 | Worst CVaR95 | Worst environment | Worst 95% cluster CI |
|---|---:|---:|---|---:|
| No hedge | 12.1179 | 14.2173 | bates_high_intensity_02 | [14.2037, 14.2388] |
| Vanilla BS delta | 8.2859 | 21.1630 | bates_high_intensity_01 | [21.1340, 21.2126] |
| Continuous BS barrier delta | 8.5422 | 15.1082 | bates_high_intensity_01 | [14.9704, 15.2587] |
| Frozen ridge minimum variance | 9.1606 | 16.5271 | heston_single_boundary_extrapolation_03 | [16.3734, 16.7395] |
| Fixed nominal neural | **7.2909** | 12.7271 | bates_high_intensity_01 | [12.7079, 12.7434] |
| Selected robust neural | 7.4732 | **10.5461** | bates_high_intensity_01 | [10.5346, 10.5634] |

Relative to nominal neural, robust neural lowered worst CVaR by 2.1810, or 17.1%,
but raised mean-environment CVaR by 0.1822, or 2.5%. On the common worst environment,
the paired robust-minus-nominal difference was -2.1810 with cluster interval
[-2.1954, -2.1677]. Robust had lower CVaR in 7 of 24 environments and higher CVaR in
17; none of those paired cluster intervals crossed zero.

The robust policy therefore supports the narrow primary hypothesis about worst-case
risk, not a claim of uniform dominance. In the nominal environment, vanilla delta was
best at 3.1294, followed by ridge at 5.5234, nominal neural at 5.5664, and robust
neural at 6.4200.

## Model-family breakdown

Mean primary CVaR within each frozen category:

| Category | Nominal neural | Robust neural | Robust - nominal |
|---|---:|---:|---:|
| Nominal Heston | 5.5664 | 6.4200 | 0.8536 |
| Heston interpolation | 6.8763 | 7.4336 | 0.5574 |
| Heston corners | 6.4334 | 6.6052 | 0.1718 |
| Heston extrapolation | 7.1451 | 7.5894 | 0.4442 |
| Bates low intensity | 6.4056 | 6.7559 | 0.3503 |
| Bates high intensity | 11.2887 | 9.9746 | **-1.3140** |
| Bates negative jump | 9.9659 | 8.6793 | **-1.2866** |
| Bates symmetric control | 7.9550 | 8.2402 | 0.2852 |
| Persistent-high regime | 7.0394 | 7.6592 | 0.6198 |
| Late-transition regime | 5.1211 | 6.0225 | 0.9014 |

The benefit is concentrated in severe jump misspecification. Robust training did not
improve average Heston, low-jump, symmetric-jump, or regime performance.

## Costs, turnover, and conditional results

At the primary specification, robust mean turnover was 0.9084 versus 1.3566 for
nominal neural, and mean transaction cost was 0.0453 versus 0.0679. Both reductions
are about one third. At 10 bps, mean CVaR was 7.9881 for robust and 8.4988 for nominal;
at zero cost it was 7.9161 and 7.7791 respectively. The cost-conditioned policy state
means these are distinct policies' actions at each disclosed cost, not merely a fixed
position sequence with costs added afterward.

Near the barrier, robust mean CVaR was 9.1146 versus 8.3835 nominal; far from the
barrier it was 6.1943 versus 6.3599. On surviving paths it was 7.5773 versus 7.4237.
Knocked-out-path CVaRs were negative for both because liquidation and prior hedge
gains can leave positive centred P&L; robust was -9.7822 versus -10.3772 nominal.

The common nominal-Heston premium secondary analysis is retained in every metric row.
For the nominal environment its pricing adjustment was small: total-seller CVaR was
6.4210 robust and 5.5674 nominal, close to the corresponding hedge-only values.

## Artifacts and interpretation

- `reports/final/metrics.json`: every primary, secondary, normalized, total-seller,
  turnover, cost, saturation, and conditional metric.
- `reports/final/paired_comparisons.json`: robust-minus-comparator primary CVaR and
  paired cluster intervals for every environment.
- `reports/final/headline.json`: the frozen primary frontier and propagated
  worst-environment intervals.
- `reports/final/final_access.json`: commit/config/manifest/checkpoint hashes and output
  hashes.

No model was retuned, no failed environment was removed, and no result triggered a
new checkpoint. These are synthetic risk-neutral simulation results, not historical
profitability or live-trading evidence.
