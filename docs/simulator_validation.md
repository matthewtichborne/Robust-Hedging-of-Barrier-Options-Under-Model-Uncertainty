# Phase 0 simulator validation

## Frozen smoke experiment

The seeded reference experiment uses:

- `S0 = 100`, `K = 100`, `T = 0.25` years;
- `r = q = 0`, `sigma = 0.20`;
- 21 exact GBM steps;
- 100,000 independent paths;
- NumPy generator seed `20260827`;
- maximum absolute error of four estimated standard errors for terminal mean and
  discounted call price;
- maximum 3% relative error for terminal variance.

The price comparison uses the sample standard error of discounted pathwise payoffs.
The terminal-mean comparison uses the sample standard error of terminal spot. These
are fixed smoke tolerances, not evidence about repeated confidence-interval coverage.

## Deterministic checks

- With `sigma = 0`, every simulated path equals
  \(S_0\exp((r-q)t)\) at each date.
- A supplied one-step normal shock is compared directly with the exact transition.
- An identical seed reproduces the entire path array bit for bit.
- Invalid parameters, non-finite inputs, and driver-shape mismatches are rejected.
- The vanilla payoff and a standard at-the-money Black--Scholes value are regression
  tested independently.

## How to run

```bash
make validate-gbm
```

The command emits a JSON report and exits non-zero if a frozen tolerance is breached.
Observed values should be recorded only after running the checked-in implementation;
no performance or validation result is invented in advance.

## Recorded Phase 0 run

Run on 2026-08-27 with Python 3.14.3, NumPy 2.5.2, and the frozen inputs above:

| Quantity | Theory/reference | Estimate | Standardised error |
|---|---:|---:|---:|
| terminal spot mean | 100.000000 | 99.973623 | -0.832 SE |
| terminal spot variance | 100.501671 | 100.603249 | 0.101% relative |
| discounted call price | 3.987761 | 3.969122 | -0.951 SE |

The run passed all frozen tolerances. These values are validation evidence only, not
research performance results.
