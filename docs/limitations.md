# Limitations and claim boundary

- All primary results are generated experiments, not historical market performance.
- Parameter ranges are stylised environments rather than a unique market calibration.
- The underlying is assumed tradable at the simulated price plus proportional cost.
  Market impact, discrete bid--ask dynamics, funding frictions, and liquidity
  constraints are omitted.
- Variance is observable to the nominal policy although latent in real markets. A
  latent-variance policy was studied and selected for the robust strategy, but no
  noisy filtering or volatility-estimation layer is included.
- The contract is monitored at discrete rebalance dates. This differs from continuous
  monitoring; the classical barrier hedge intentionally uses the continuous formula.
- A finite 24-environment suite cannot prove robustness to all market dynamics.
- CVaR estimates require large tail samples and remain subject to Monte Carlo
  uncertainty. Three independent clusters make the bootstrap intervals coarse.
- Neural training is non-convex and sensitive to seed and optimisation choices.
- Heston parameter randomisation shifts risk rather than improving every environment:
  robust won in 7 of 24 final environments and lost in 17.
- Lower hedging CVaR does not imply a profitable option-selling strategy. The primary
  centred hedge-only error deliberately removes valuation level.

The robust result should therefore be stated precisely: under the frozen simulated
suite, equal-capacity Heston-randomised training reduced the maximum observed CVaR
relative to nominal training, chiefly in severe unseen Bates jump stresses, while
slightly worsening mean-environment CVaR.
