# Phase 7 parameter-robust neural hedge

This specification was frozen before the formal paired run. It uses only sampled
Heston training environments and the already disclosed development evaluation suite.
Bates and regime switching remain unseen during training.

## Frozen fair comparison

For each of three model seeds, nominal and robust policies begin with identical weights
and use the Phase 6 architecture, 120 Adam updates, learning rate 0.002, 21 steps,
5-bp costs, and 512 path presentations per update. The nominal policy draws 512 paths
from a 2,048-path nominal Heston set. The robust policy draws 128 paths from each of
four 512-path Heston environments. Both therefore receive 61,440 training-path
presentations and have 1,377 parameters.

Robust environments sample volatility levels rather than variances uniformly:
initial and long-run volatility `[0.12, 0.35]`, `kappa [0.5, 5]`, `xi [0.2, 1]`, and
`rho [-0.9, -0.2]`. Parameters are sampled once per environment, never per time step.
Feller violations are allowed and reported.

Each environment has its own 95% CVaR estimate. The robust objective is the normalized
smooth maximum

`logsumexp(beta * environment_CVaRs) / beta - log(n_env) / beta`

with provisional development `beta = 1`. The normalization makes equal group risks
aggregate to that common value.

## Frozen validation

Unit tests require deterministic, seed-sensitive bounded sampling and verify that the
smooth objective is normalized and approaches the maximum as beta increases. The
phase passes only if:

- all model, sampling, training-path, and evaluation seeds are distinct;
- sampled parameters lie within every frozen range and repeat exactly for a fixed seed;
- nominal and robust parameter counts and path-presentation budgets are identical;
- every nominal CVaR and robust smooth-worst objective falls from its initial value;
- positions are exactly zero after knock-out and every reported metric is finite.

The policies are evaluated pairwise on the same 5,000 paths in each disclosed
development environment. Performance superiority is not a Phase 7 pass condition;
the table must disclose every seed-level robust-minus-nominal CVaR difference.

## Frozen results

The formal run passed on 2026-09-03. Both policies have 1,377 parameters and each run
presented 61,440 paths to each policy. All 12 sampled Heston environments were inside
the frozen ranges; 58.33% violated the Feller condition. Every training objective fell:
nominal `11.2636 -> 5.2828`, `10.9522 -> 5.8528`, `11.2193 -> 5.2239`; robust
`11.9556 -> 6.5484`, `12.7875 -> 6.9586`, `12.2900 -> 6.2203`.

The table shows means across the three paired seeds at 5 bps. A negative difference
favours robust training.

| Environment | Nominal CVaR95 | Robust CVaR95 | Robust - nominal | Nominal turnover | Robust turnover |
|---|---:|---:|---:|---:|---:|
| nominal_heston | 5.5802 | 6.0152 | 0.4351 | 1.1689 | 0.8954 |
| heston_in_range | 5.6599 | 6.4828 | 0.8228 | 1.1048 | 0.8746 |
| heston_corner | 6.9953 | 6.1723 | -0.8230 | 1.5593 | 1.0611 |
| development_bates | 7.3622 | 6.7220 | -0.6402 | 1.1677 | 0.8987 |
| development_regime | 5.9878 | 6.5482 | 0.5605 | 1.1429 | 0.8794 |

Every individual seed-level difference remains available in the CLI JSON. Robust
training helped the difficult Heston corner and the unseen Bates family, but did not
improve nominal, in-range Heston, or regime CVaR. It reduced turnover in every row.
This development result does not establish the project hypotheses.
