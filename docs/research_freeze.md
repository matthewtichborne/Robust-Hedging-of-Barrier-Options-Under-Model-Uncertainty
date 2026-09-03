# Research freeze

Status: frozen on 2026-09-03 after the precommitted one-time confirmation protocol.
The selected checkpoint fields were populated mechanically from its audit. No final
stress manifest or final path was generated or inspected by this freeze.

## Question, estimand, and contract scope

The primary question remains whether Heston-parameter-randomized training reduces
worst-environment hedge-only loss and 95% CVaR when dynamics differ from training.
The primary loss is centred option payoff minus self-financing stock gains plus all
one-way proportional trading costs. This is hedge-only error: the initial premium is
the sample mean payoff and no valuation edge is claimed.

The primary zero-rebate up-and-out call has `S0 = K = 100`, barrier `H = 120`, maturity
`T = 0.25`, and `r = q = 0`. Final robustness also evaluates barriers 115 and 130.
Monitoring occurs on every rebalance date. The primary grid is 63 steps and the
alternative is 21; 126 steps remains numerical sensitivity only. The European call
with matching spot, strike, and maturity is the accounting control.

## Generators and environments

GBM uses exact lognormal transitions. Heston uses the martingale-corrected Andersen
QE implementation. Bates adds drift-compensated compound-normal log jumps. Regime
switching uses the validated projected Euler variance scheme and a two-state Markov
chain. All use NumPy PCG64 through `default_rng` and float64 simulation.

The nominal Heston parameters are `v0 = theta = 0.04`, `kappa = 2`, `xi = 0.5`, and
`rho = -0.7`. They represent a transparent 20% volatility level with moderate mean
reversion, sizeable volatility-of-volatility, and equity-style leverage correlation;
they were the engineering reference from Phase 3 and were not selected on neural
performance.

Robust training samples environment-level values uniformly: initial and long-run
volatility `[0.12, 0.35]`, `kappa [0.5, 5]`, `xi [0.2, 1]`, and
`rho [-0.9, -0.2]`. Feller violations are retained. Bates and regime environments are
never used for training.

The confirmation suite is exactly the three parameter sets in
`configs/confirmation.yaml`, crossed with 21/63 steps and 5/10-bp costs. It is
accessed once. The final suite will be generated only in Phase 10 using the committed
recipe and seed in `configs/final_experiment.yaml`; exact generated combinations must
be committed to an immutable manifest before strategy evaluation.

## Strategies and learned policies

Final strategies are no hedge, vanilla Black--Scholes delta, continuous-monitoring
Black--Scholes barrier delta with immediate knockout liquidation, the frozen ridge
minimum-variance hedge, a fixed nominal neural policy, and the confirmation-selected
robust neural policy. Every strategy receives identical paths per scenario.

The neural state has eight causal normalized fields: log moneyness, log barrier
distance, time remaining, variance or a fixed zero placeholder, alive state, previous
hedge, cost rate, and barrier delta. A time-shared two-layer SiLU network emits a
target position bounded by `2*tanh`. Positions are exactly zero after knockout.
Float32 policy arithmetic is used on float64-generated paths.

The nominal neural comparator is retrained once from a fixed 32-by-32 direct,
variance-observable specification on nominal Heston with seed 20261611, training-path
seed 20261601, 2,048 stored paths, minibatches of 512, 120 Adam updates, learning rate
0.002, 21 steps, and 5-bp costs. It is not selected on confirmation.

The robust checkpoint is selected from the three frozen candidates in
`configs/confirmation.yaml`. Selection minimises worst confirmation-scenario 95%
CVaR, then mean confirmation CVaR, then candidate ID. No composite score is used.
Confirmation cannot add candidates or trigger tuning. A clearly unstable composition
may be rejected only by this predeclared comparison with the simplified candidate.

The one-time confirmation selected `simplified_latent_beta2`: a direct 32-by-32
network with latent variance, beta 2, learning rate 0.002, 120 updates, 5-bp training,
and 21 training steps. Its checkpoint SHA-256 is
`7758ce1764a295d1df566986781c8b17b240c6d4d890ca19a6a44293f706a8d6`. The complete
selection record is immutable in `reports/confirmation/phase_nine.json`.

## Costs, objectives, and budgets

Final reporting uses 0, 1, 5, and 10-bp one-way proportional costs, including initial
establishment, every rebalance, and liquidation. Five bps is central. Neural training
uses empirical Rockafellar--Uryasev 95% CVaR; robust training takes a normalized
log-mean-exp over environment CVaRs. Adam has no learning-rate schedule, gradients are
clipped at norm 10, and no early stopping or final-data checkpoint selection is used.
The exact selected robust budget is copied from the confirmation record.

## Final metrics and inference

Primary metrics are 95% CVaR, worst- and mean-environment 95% CVaR, terminal P&L
standard deviation, centred-error RMSE, mean transaction cost, and mean turnover.
Secondary metrics are mean/median loss, 99% CVaR, sample maximum, probability loss
exceeds 5 currency units, interquartile range, position saturation, average absolute
hedge, trade count, and results by barrier proximity and knockout outcome.

The final experiment uses 20,000 paths per environment/frequency and three independent
path seeds. Strategy differences use identical paths and paired percentile bootstrap
confidence intervals with 2,000 resamples at 95% confidence. Worst-environment
intervals use the three independent path-seed populations as paired clusters, resample
within every environment, and propagate the maximum. This deliberately reflects
between-seed uncertainty but yields coarse intervals with only three clusters and is
reported as a limitation. Differences are two-sided. Absolute and percentage
differences are shown; Holm correction applies if secondary p-values are reported.
Economic magnitude is discussed separately from statistical significance.

## Leakage, provenance, and access control

Training, confirmation, final-generation, final-path, bootstrap, and numerical seeds
are disjoint. Normalisation is analytic and fixed. Final environment parameters may
not be used for design or training. Final access requires an explicit unlock and an
audit containing timestamp, commit, configuration hash, manifest hash, checkpoint
hashes, and dirty-worktree state. No post-final tuning is allowed.

The confirmation implementation commit is
`39344434ea45c0b44ffb860976a3b58594369de2`. The dependency lock SHA-256 is
`d4995589904c2f2ae37008660ee74451809da5b759a21ae9f6b2a5b8f3425cd5`. Source and
configuration hashes are recorded in `configs/final_experiment.yaml`; the one-time
confirmation audit records the exact access commit and chosen checkpoint hash.
