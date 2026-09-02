# Phase 4 Bates and regime-switching validation

This document froze the disclosed development generators and pass criteria before the
formal seeded results were produced. These configurations are engineering validators,
not the final stress suite. No final stress parameter or result is present here.

## Frozen Bates experiment

The Heston background is `(S0, v0, r, q, kappa, theta, xi, rho, T) =
(100, 0.04, 0, 0, 2, 0.04, 0.5, -0.7, 0.25)`. Compound-Poisson log jumps use
`lambda = 1`, `mu_J = -0.08`, and `sigma_J = 0.12`. The call strike is 100. The
experiment uses 30,000 paths, 63 steps, and seed 20260904.

It passes only if all of the following hold:

- the total jump-count mean is within four theoretical standard errors;
- the total jump-count variance is within 4% of its Poisson value;
- each of the probabilities of zero, one, or at least two jumps is within 0.005 of
  its Poisson probability;
- aggregate log-jump mean is within four theoretical standard errors and its variance
  is within 6% of the compound-Poisson value;
- discounted terminal spot is within four standard errors of its martingale target;
- the Monte Carlo vanilla-call price is within four standard errors of an independent
  Bates Fourier price;
- zero jump intensity reproduces the QE-M Heston spot and variance paths bit for bit;
- the zero-intensity Bates Fourier price differs from Heston by no more than `1e-10`.

## Frozen regime-switching experiment

The two-state model uses the disclosed file
`configs/environments/development_regime.yaml`, 30,000 paths, 63 steps, and seed
20260905. The transition matrix is explicitly a per-step matrix at this frozen grid;
changing the grid without transforming the matrix changes the environment. The latent
regime is retained only for validation and future evaluation, not exposed as a hedge
feature.

It passes only if all of the following hold:

- every empirical transition probability is within 0.003 of its target;
- empirical high-regime occupancy at every date is within 0.01 of the Markov recursion;
- discounted terminal spot is within four standard errors of its martingale target;
- no stored variance is negative;
- a deterministic alternating-chain fixture reproduces its exact regime sequence;
- that fixture proves that the pre-transition regime selects the interval parameters.

## Frozen results

Both frozen commands passed on 2026-09-02.

### Bates

- Jump count: mean `0.244000`, variance `0.241072`, versus Poisson mean and variance
  `0.25`; maximum zero/one/multiple probability error `0.003233`.
- Aggregate log jump: mean `-0.019443` versus `-0.020000`; variance `0.005123`
  versus `0.005200`.
- Compensator `-0.0702132312`; discounted-spot martingale error `1.017928` standard
  errors.
- Fourier call price `4.5786256795`; Monte Carlo `4.5760269844` with standard error
  `0.0340552199`.
- At zero intensity, maximum spot difference, variance difference, and Fourier price
  difference were all exactly zero.

### Regime switching

- Empirical transition matrix `[[0.97996705, 0.02003295], [0.05034013,
  0.94965987]]`; maximum target error `0.00034013`.
- Final high-state occupancy `0.27816667` versus expected `0.28482819`; maximum
  occupancy-path error `0.00796309`.
- Discounted-spot martingale error `-1.807456` standard errors; minimum stored
  variance `0.0`.
- The deterministic flip and pre-transition parameter-selection fixtures both passed.

These results satisfy the Phase 4 exit criterion. They validate generator mechanics;
they do not constitute stress-test performance or a claim about hedging robustness.
