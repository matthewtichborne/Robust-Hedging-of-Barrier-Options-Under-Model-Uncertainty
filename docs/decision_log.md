# Decision log

## 2026-08-27 — Phase 0 boundary

- Adopted the implementation plan as the source of truth.
- Froze only the research question and Phase 0 scope. The full experimental freeze is
  intentionally deferred until Phase 9.
- Did not create or inspect a final stress-suite manifest.
- Excluded Heston, Bates, regime switching, barrier logic, and learned policies.

## 2026-08-27 — Independent numerical reference

- Chose NumPy for the exact GBM reference so later PyTorch generators can be checked
  against an implementation with an independent execution path.
- Used exact lognormal transitions, not Euler steps.
- Allowed explicit injected normal draws to support hand fixtures and later common
  random numbers.
- Added only the scalar Black--Scholes call price needed to validate the Phase 0
  vanilla experiment. Greeks and delta hedging remain Phase 1 work.

## 2026-08-27 — Accounting convention

- Represented a strategy by target underlying holdings at the start of each interval.
- Charged one-way proportional costs on initial establishment, every target change,
  and final liquidation.
- Used continuous cash compounding at the configured constant risk-free rate.
- Defined positive P&L from the short option seller's perspective and loss as its
  negative.
- Kept a full ledger and made the collapsed P&L identity a runtime invariant.

## 2026-08-27 — Tooling

- Declared Python 3.12+ and a small Phase 0 dependency surface: NumPy plus pytest,
  Ruff, and mypy for development.
- Generated `uv.lock` so the declared environment can be reproduced exactly.
- Kept smoke parameters in YAML for continuity with the planned repository, while
  passing them explicitly to the CLI until the validated configuration layer is built.

## 2026-08-27 — Phase 0 validation result

- Ran the complete CPU workflow under Python 3.14.3.
- All 20 unit, deterministic accounting, and numerical tests passed.
- Ruff reported no issues after one import-order correction.
- Mypy strict mode reported no issues across 14 source files.
- The seeded 100,000-path GBM/vanilla experiment passed its frozen mean, variance,
  and price tolerances. Exact observed values are recorded in
  `docs/simulator_validation.md`.

## 2026-08-27 — Phase 1 design freeze

- Chose analytic vectorised Black--Scholes Greeks with SciPy's stable normal CDF and an
  independent scalar price path retained for regression checks.
- Defined vega and rho per unit parameter and theta as the calendar-time derivative.
- Used asymptotic two-sided normal confidence intervals with sample standard errors for
  transparent Monte Carlo pricing.
- Coupled all hedge grids by aggregating one 126-step Brownian driver, ensuring paired
  pathwise comparisons and effectively identical terminal spots.
- Froze grids, seed, costs, and pass criteria in `docs/phase_one_validation.md` before
  running the Phase 1 result command.
- Restricted the self-financing validation to `q = 0` rather than silently omitting
  dividend cash flows.

## 2026-09-02 — Phase 1 validation result

- The locked workflow passed all unit, accounting, analytic, and numerical checks.
- Analytic delta, gamma, vega, theta, and rho matched fixed reference values and
  central finite differences.
- The frozen Monte Carlo interval covered the analytic call value, and the discounted
  spot satisfied the martingale tolerance.
- Zero-cost delta-hedge dispersion decreased strictly over all five rebalance grids.
- Transaction costs increased and mean seller P&L decreased monotonically over the
  frozen 0/1/5/10-bp cost grid.
- Exact outputs are recorded in `docs/phase_one_validation.md`; no barrier, Heston,
  Bates, regime, neural, confirmation, or final-suite work was performed.

## 2026-09-02 — Phase 2 design freeze

- Adopted discrete monitoring at every path date, including initial and final dates,
  with equality at the barrier causing immediate knock-out and no revival.
- Selected the continuous-monitoring Black--Scholes up-and-out closed form and analytic
  spot delta as the classical benchmark, explicitly retaining its mismatch to the
  discrete contract.
- Added an independent absorbing-transition-density quadrature price oracle rather
  than validating the formula against itself.
- Coupled five monitoring grids through one 252-step Brownian driver and froze the
  seed, path count, cost rates, and pass conditions in `docs/phase_two_validation.md`
  before producing Phase 2 results.
- Kept Brownian-bridge correction out of scope, as required until the discrete project
  is complete.

## 2026-09-02 — Phase 2 validation result

- All 48 accounting, unit, analytic, and numerical tests passed.
- The continuous barrier price agreed with independent killed-density quadrature to
  `8.88e-15`; analytic delta agreed with central differencing to `1.04e-09`.
- Discrete price decreased and knock-out frequency increased monotonically over the
  nested 7/21/63/126/252 monitoring grids.
- The 63-step zero-cost barrier hedge reduced P&L standard deviation from 4.544491 for
  no hedge to 1.358921. This is a GBM control result, not a robustness result.
- Post-knock-out targets were exactly zero; deterministic tests verified immediate and
  final-date liquidation costs.
- Full outputs are recorded in `docs/phase_two_validation.md`. No Phase 3 generator or
  final stress-suite artifact was created or inspected.

## 2026-09-02 — Phase 3 design freeze

- Kept the plan's provisional nominal Heston vector and explicitly recorded its
  Feller ratio of 0.64 rather than projecting it into the Feller condition.
- Chose projected full-truncation Euler as a transparent debugging reference and
  Andersen QE with `psi_c = 1.5` plus conditional martingale correction as production.
- Added exact deterministic-variance handling at `xi = 0` to avoid singular scheme
  formulas and provide a clean limiting-case oracle. Both schemes ignore `rho` and use
  the same spot-normal stream because the variance Brownian shock vanishes.
- Chose an independent characteristic-function `P1/P2` European-call pricer with a
  stable square-root branch.
- Froze refinement grids, driver coupling, seed, and pass conditions in
  `docs/phase_three_validation.md` before recording results.
- Before accepting results, increased the Fourier integration cutoff from 150 to 250
  after the stability test measured a `6.1e-7` truncation difference at 150. Cutoffs
  250 and 300 agree within `5.3e-11`; stochastic tolerances were not changed.
- Before final acceptance, tightened refinement validation to require monotonically
  shrinking paired QE/Euler price differences and a finest-grid difference within four
  paired standard errors. Added explicit handling and tests for the absorbing
  `v0 = theta = 0` variance state.
- Preserved the frozen random-stream order (variance normals, independent spot normals,
  then uniforms) when clipping generated uniforms into the open unit interval. A
  pre-commit reproduction run detected and prevented an accidental seed-identity
  change.

## 2026-09-02 — Phase 3 validation result

- All 60 accounting, unit, analytic, and numerical tests passed.
- The independent semi-analytic call price was 3.773262. Finest QE and Euler Monte
  Carlo prices were within two standard errors of that value.
- Empirical Brownian correlation was -0.699991 against the -0.70 target; finest mean
  terminal variances were 0.040362 (QE) and 0.040395 (Euler) against 0.04.
- Discounted-spot martingale errors were -2.101 SE (QE) and -2.085 SE (Euler), within
  the frozen four-SE threshold.
- The absolute paired QE/Euler call difference contracted from 0.015920 at 21 steps to
  0.001737 at 252 steps and was within four paired standard errors of zero.
- The `xi = 0` variance trajectory was exact to machine representation, and its Monte
  Carlo call price passed the independent deterministic-variance reference.
- Full outputs are recorded in `docs/phase_three_validation.md`. Bates, regime
  switching, learned hedges, and the final stress suite remain untouched.

## 2026-09-02 — Phase 4 design freeze

- Defined independent lognormal compound-Poisson Bates jumps and used the exact
  relative-jump compensator in the spot drift.
- Aggregated multiple within-step normal log jumps exactly conditional on the Poisson
  count, then added them to the already validated QE-M spot transition.
- Selected a characteristic-function Bates vanilla price as an independent reference
  and made zero jump intensity reproduce Heston paths bit for bit.
- Defined a jump-free two-state Markov volatility generator in which the state at a
  date selects interval parameters and the transition occurs at interval end.
- Declared the transition matrix to be per step at the frozen 63-step grid and retained
  the regime label as evaluation-only metadata.
- Froze the disclosed development configurations, seeds, sample sizes, deterministic
  fixtures, and pass criteria in `docs/phase_four_validation.md` before producing any
  formal result.
- Did not create or inspect the final stress suite and did not begin hedge training.

## 2026-09-02 — Phase 4 validation result

- Both disclosed 30,000-path, 63-step generator experiments passed every frozen
  criterion without changing a tolerance.
- Bates jump-count and aggregate log-jump moments matched their compound-Poisson
  targets; its discounted spot was within 1.02 standard errors of the martingale
  target, and its call price matched the independent Fourier reference.
- Zero jump intensity reproduced QE-M Heston spot paths, variance paths, and Fourier
  prices exactly.
- Regime transition frequencies and date-by-date occupancy matched the Markov targets;
  discounted spot was within 1.81 standard errors of its martingale target.
- Deterministic fixtures confirmed exact alternating transitions and that the regime
  before transition selects each interval's parameters.
- The final stress suite remains uncreated and uninspected; learned hedging remains
  out of scope through this phase.

## 2026-09-02 — Phase 5 design freeze

- Chose a per-date local-risk ridge regression of discounted terminal liability on
  current-state features and their interaction with the next discounted spot change.
- Used an intercept, scaled observable variance, and the already validated continuous
  Black--Scholes barrier delta. The latter compactly represents current spot,
  moneyness, barrier proximity, time, and alive history for the fixed contract.
- Froze a four-value ridge grid, independent fit/selection/stability seeds, common
  `[-2, 2]` position bounds, 63 rebalances, and 0/5-bp costs.
- Restricted fitting and ridge selection to nominal Heston. Disclosed Bates and regime
  environments remain model-family evaluation cases rather than training data.
- Froze two additional Heston development environments and five disjoint evaluation
  seeds. These are development cases, not confirmation or final stress cases.
- Froze leakage, coefficient/prediction stability, post-knockout, common-population,
  and nominal-control pass criteria in `docs/phase_five_validation.md` before the
  formal run.

## 2026-09-02 — Phase 5 validation result

- The frozen workflow selected ridge `1e-6` using independent nominal-development
  paths; no tolerance or candidate was changed after the formal run.
- Independent fits passed coefficient and position stability criteria: coefficient
  relative L2 difference `0.336996`, hedge relative RMSE `0.141640`, and correlation
  `0.959477`.
- All four strategies used identical evaluation paths within each environment, every
  seed partition was disjoint, and all post-knock-out positions were exactly zero.
- The minimum-variance hedge improved nominal zero-cost P&L standard deviation versus
  no hedge and vanilla delta, satisfying the frozen exit criterion.
- The complete table documents higher turnover and weak Heston-corner extrapolation;
  those adverse results were retained without post-result tuning.
- No neural policy, confirmation environment, research freeze, or final stress suite
  was created or inspected.

## 2026-09-03 — Phase 6 design freeze

- Selected a shared direct 2x32 SiLU policy with eight analytically scaled causal
  inputs, observable variance, a `[-2, 2]` output bound, and exact post-knock-out zero.
- Implemented direct differentiable self-financing hedge loss, including initial,
  rebalance, and liquidation costs, rather than introducing an RL algorithm.
- Selected the Rockafellar--Uryasev 95% CVaR objective with jointly optimised `eta` and
  centred hedge-only liability.
- Froze three independent training/model seeds, equal training budgets, a small-batch
  overfit diagnostic, common-path disclosed evaluation, and all acceptance checks in
  `docs/phase_six_validation.md` before formal training.
- Added PyTorch as a pinned runtime dependency. No confirmation or final artifact was
  created or inspected.

## 2026-09-03 — Phase 6 initial-run defect

- The first formal command failed the frozen overfit and across-seed stability checks.
  Inspection showed that the reported full-batch objective used the slowly moving
  minibatch-trained `eta`, rather than evaluating the mathematical minimum over `eta`.
- Corrected reporting to evaluate CVaR at the full-batch empirical quantile while
  retaining joint `eta` optimisation during gradient updates.
- Zero-initialised the final policy layer so all seeds begin at the same zero-hedge
  function; hidden weights and all training randomness remain seed-specific. This
  removes accidental initial-output dispersion without changing architecture, budget,
  data, objective, or any frozen acceptance threshold.

## 2026-09-03 — Phase 6 validation result

- The corrected unchanged-budget run passed all frozen convergence, small-batch,
  across-seed, position-bound, and post-knock-out checks.
- Three independent nominal policies achieved development CVaRs of `4.9882`, `5.7662`,
  and `4.8341` on the common nominal paths.
- The neural mean did not beat vanilla delta on nominal CVaR, while using about half
  its turnover. On disclosed Bates paths the neural mean CVaR was lower than both
  classical deltas. These mixed development results were retained without selection.
- Checkpoint round trips reproduce policy outputs exactly. No confirmation or final
  path, metric, or environment was accessed.

## 2026-09-03 — Phase 7 design freeze

- Froze uniform Heston training ranges over volatility levels, mean reversion,
  vol-of-vol, and correlation; parameters are sampled once per environment.
- Kept Bates and regime switching excluded from training and retained Feller-violating
  samples rather than projecting them.
- Defined environment-level empirical CVaRs and a normalized log-mean-exp smooth worst
  objective with provisional development `beta = 1`.
- Matched nominal and robust policy architecture, initial weights, optimizer, updates,
  per-update and total path presentations, costs, bounds, and evaluation paths.
- Froze three paired runs, all seeds, sampler tests, budget checks, and convergence
  criteria in `docs/phase_seven_validation.md` before formal training.

## 2026-09-03 — Phase 7 validation result

- The frozen sampler generated 12 in-range Heston environments, 58.33% of which
  violated the Feller condition; fixed-seed reproduction was exact.
- Nominal and robust policies had 1,377 parameters and exactly 61,440 path
  presentations per run. Every training objective decreased and post-knock-out
  positions were exactly zero.
- Robust training improved mean development CVaR in the Heston corner and Bates cases,
  but worsened nominal, in-range Heston, and regime cases. It reduced mean turnover in
  all five environments.
- All paired seed-level differences are retained. No claim of general robustness is
  made from this mixed development result.

## 2026-09-03 — Phase 8 design freeze

- Capped development selection at ten declared trials: one baseline and nine
  one-factor alternatives covering every Phase 8 decision in the implementation plan.
- Froze the Heston training environments, common disclosed evaluation populations,
  all seed roles, a central 5-bp evaluation cost, and worst-development-CVaR selection.
- Required all successes and failures to remain in the report and prohibited adaptive
  follow-up trials.
- Kept confirmation and final stress data out of scope. Phase 8 selections will be
  treated only as candidate inputs to Phase 9.

## 2026-09-03 — Phase 8 validation result

- All ten frozen trials completed with finite metrics; no run failed or was excluded.
- Worst-development-CVaR comparisons selected the 64-unit architecture, direct form,
  latent variance, beta 2, learning rate 0.001, 120 updates, zero-cost training, and
  63 rebalancing steps.
- Evaluation remained at the frozen central 5-bp cost. The cost selection concerns
  the training assumption and does not change that reporting convention.
- Recorded the full table, including the residual policy's poor Bates tail and all
  non-selected outcomes. The marginal selections have not been tested jointly and
  are not confirmation evidence.
- No confirmation or final stress suite was created or inspected.

## 2026-09-03 — Phase 9 pre-confirmation research freeze

- Limited confirmation to three predeclared candidates: the Phase 7 baseline, the
  complete composition of Phase 8 marginal choices, and a simplified latent-variance,
  beta-2 candidate.
- Froze three new generator settings crossed with 21/63 rebalances and 5/10-bp costs,
  5,000 paths per scenario, disjoint seeds, and worst-scenario CVaR selection with
  deterministic tie-breakers.
- Froze the contract grid, final cost/frequency grid, generator schemes, nominal and
  robust training rules, strategy set, metrics, inference, final-suite generation
  recipe, and access controls in `docs/research_freeze.md` and
  `configs/final_experiment.yaml`.
- Committed the confirmation implementation before access. No confirmation path had
  been simulated and no final manifest or final path existed at this point.

## 2026-09-03 — Phase 9 one-time confirmation result

- Accessed confirmation once at clean commit `c5745fc`; the audit now prevents a
  second execution and retains all 36 scenario results.
- The baseline, full marginal composition, and simplified candidate had worst 95%
  CVaRs of 8.3930, 7.9428, and 7.8554 respectively. The simplified latent-variance,
  beta-2 policy won the frozen worst-risk rule.
- The baseline had better mean CVaR than the selected policy. This trade-off is
  retained rather than changing the criterion after seeing confirmation.
- Froze the selected 1,377-parameter checkpoint and SHA-256. The full composition's
  extra width, lower learning rate, zero-cost training, and 63-step training were
  removed through the predeclared simplified candidate, not a new trial.
- No final stress manifest or final path was generated or inspected.

## 2026-09-03 — Phase 10 generator freeze before manifest generation

- Converted the already frozen category counts, stratified-PCG64 procedure, and seed
  into exact parameter rules before generating any final environment.
- Required 24 uniquely named environments, three unique future path seeds each,
  Heston interpolation/corner/single-boundary-extrapolation invariants, both sides of
  the Feller condition, four Bates stress types, and two regime stress types.
- Defined regime transition dynamics in frequency-independent continuous-time terms,
  except for the explicit late-transition stress, which uses a frozen transition-time
  fraction.
- Added a one-time clean-commit generator and audit. It serializes parameters only;
  Phase 10 performs no path simulation and no policy evaluation.

## 2026-09-03 — Phase 10 manifest generation result

- Generated 24 final environment records from clean commit `9eeb18d` using frozen
  seed 20261401 and committed all exact parameters and 72 future path seeds.
- Every structural, range, Feller-coverage, Bates, regime, identifier, and seed
  invariant passed. The manifest SHA-256 is `9fc495...d84b92`.
- Added an explicit unlock and SHA-256 check to the loader. Existing manifest and
  audit files prevent regeneration.
- Simulated no stochastic path and evaluated no strategy. Final results remain wholly
  unseen until Phase 11.

## 2026-09-03 — Phase 11 implementation freeze before final access

- Implemented frequency-consistent continuous-time regime transitions and the frozen
  explicit late-transition rule, validated on alternate-seed fixtures.
- Operationalized the required total-seller-loss secondary analysis with independent
  200,000-path nominal-Heston premiums; the primary remains centred hedge-only loss.
- Fixed the Phase 5 ridge alpha at `1e-6` and fit it separately for the six frozen
  barrier/frequency combinations without further selection.
- Froze aggregation across three independent path-seed clusters and 2,000 paired
  cluster-bootstrap resamples. This captures between-seed variability but its coarse
  three-cluster resolution must be disclosed.
- The complete 144-row-per-environment schema passed on an alternate-seed fixture.
  No committed final manifest was loaded and no final path was simulated.

## 2026-09-03 — Phase 11 final result

- Unlocked final data once at clean commit `8a04e3d`; manifest and selected-checkpoint
  hashes matched. Generated 3,456 complete metric rows and 120 paired comparisons.
- At barrier 120, 63 rebalances, and 5 bps, robust neural reduced worst-environment
  CVaR from 12.7271 to 10.5461 (17.1%) versus nominal neural, but worsened mean CVaR
  from 7.2909 to 7.4732 (2.5%).
- Robust improved 7 of 24 environments, concentrated in high-intensity and negative-
  jump Bates stresses, while nominal neural was better in the other 17.
- Robust reduced primary mean turnover and transaction cost by about one third. It
  worsened near-barrier and nominal-environment CVaR, which are retained as important
  limitations.
- No candidate, checkpoint, environment, threshold, or inference rule was changed
  after final access.
