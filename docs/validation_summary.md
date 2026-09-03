# Numerical validation summary

This document indexes the completed validation chain. Every validation design fixed
its seeds, sample sizes, metrics, and pass tolerances before its formal run. Exact
tables remain in the linked phase reports; this summary does not replace them.

| Component | Frozen evidence | Key observed check | Status |
|---|---|---|---|
| Exact GBM | 100,000 paths, 21 steps, seed 20260827 | Call error -0.951 SE; terminal variance error 0.101% | Pass |
| Black--Scholes control | 30,000 paths, nested 1--126 steps, seed 20260828 | Analytic call inside MC interval; hedge SD fell 3.0157 to 0.3097 | Pass |
| Barrier contract/oracle | 30,000 paths, nested 7--252 steps, seed 20260902 | Closed form vs quadrature 8.88e-15; delta error 1.04e-9 | Pass |
| Heston Euler/QE-M | 30,000 paths, 21/63/252 steps, seed 20260903 | Martingale, moment, correlation, Fourier, refinement, and xi=0 limits | Pass |
| Bates | 30,000 paths, 63 steps, seed 20260904 | Poisson/jump moments, compensated martingale, Fourier and lambda=0 limits | Pass |
| Regime switching | 30,000 paths, 63 steps, seed 20260905 | Transition, occupancy, martingale, and deterministic-state fixtures | Pass |
| Minimum variance | Independent 20k fit, 10k selection, 20k stability/evaluation samples | Ridge selection, leakage separation, finite metrics and coefficient stability | Pass |
| Nominal neural | 3 model seeds, 2,048 training paths, 120 updates; 5,000 evaluation paths/environment | Gradients, CVaR orientation, checkpoint restoration, bounded positions, seed stability | Pass |
| Robust neural | 3 matched seeds and equal 61,440 path-presentation budgets | Equal capacity/compute, sampled-environment bounds, objective descent and paired evaluation | Pass |
| Development study | 10 predeclared trials, 2,000 evaluation paths/environment | All trials retained; complete finite metrics; predeclared marginal selections | Pass |
| Confirmation/freeze | 3 candidates, 12 scenarios, 5,000 paths/scenario | One-time audited selection and immutable checkpoint/freeze hashes | Pass |
| Final manifest/evaluation | 24 environments, 3 seeds, 20,000 paths/seed | 3,456 metric rows, 120 paired comparisons, hash-audited one-time access | Pass |

The validators cover deterministic fixtures, limiting cases, independent analytic or
Fourier references, common-random-number comparisons, and self-financing accounting.
They establish implementation credibility within stated tolerances; they do not prove
that stylised models reproduce market data.

Detailed evidence:

- [Phase 0 GBM](simulator_validation.md)
- [Phase 1 Black--Scholes](phase_one_validation.md)
- [Phase 2 barrier](phase_two_validation.md)
- [Phase 3 Heston](phase_three_validation.md)
- [Phase 4 Bates and regime](phase_four_validation.md)
- [Phase 5 minimum variance](phase_five_validation.md)
- [Phase 6 nominal neural](phase_six_validation.md)
- [Phase 7 robust neural](phase_seven_validation.md)
- [Phase 8 development](phase_eight_validation.md)
- [Phase 9 confirmation](phase_nine_validation.md)
- [Phase 10 manifest](phase_ten_validation.md)
- [Phase 11 final evaluation](phase_eleven_results.md)
