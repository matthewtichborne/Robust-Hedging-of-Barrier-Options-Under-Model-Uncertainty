# Robust Hedging of Barrier Options Under Model Uncertainty

## Copy-paste prompt for a new Codex task

I want to build a portfolio-quality quantitative research project called **Robust Hedging of Barrier Options Under Model Uncertainty**.

The project should investigate whether a hedging policy trained across a controlled range of stochastic-volatility environments is more robust to model misspecification, jumps, volatility-regime changes and transaction costs than conventional model-based deltas and a nominal deep-hedging policy.

Read `/Users/matthewtichborne/Documents/Job Applications/Robust_Barrier_Hedging_Project_Implementation_Plan.md` completely and treat it as the source of truth. Work incrementally from Phase 0. Do not invent performance results or CV metrics. Validate each stochastic generator and pricing component before training neural policies. Build transparent benchmarks before learned strategies. Do not inspect or tune against the final stress suite until the experimental design, training environments, policy architecture, objectives, transaction-cost scenarios and statistical tests have been frozen.

At every milestone:

1. Implement the smallest complete slice.
2. Add or update tests.
3. Run numerical validation and software checks.
4. Record methodological decisions in `docs/decision_log.md`.
5. Update reproduction instructions.
6. Summarise what changed, what was verified and what remains.

The first task is Phase 0 only: create the repository, write the frozen research question and scope, implement a minimal Black-Scholes/GBM reference experiment for a vanilla call, and verify the self-financing P&L and transaction-cost conventions on deterministic examples. Do not implement Heston, Bates or the neural hedge until the reference accounting and test infrastructure are correct.

---

## 1. Project objective

Build a fully reproducible simulation study answering:

> Does training a hedging policy across a distribution of plausible stochastic-volatility environments reduce worst-case hedging loss and 95% CVaR when the true dynamics differ from the training model?

The primary derivative will be a discretely monitored up-and-out barrier call. A European vanilla call will be used as a validation instrument and control experiment.

The finished repository should demonstrate:

1. **Stochastic modelling:** GBM, Heston, Bates jump-stochastic-volatility and regime-switching dynamics.
2. **Derivatives:** vanilla and barrier payoffs, pricing, Greeks, barrier state and dynamic hedging.
3. **Numerical methods:** Monte Carlo, quasi-Monte Carlo, variance reduction, discretisation studies and numerical differentiation.
4. **Machine learning:** end-to-end neural hedging with a clearly specified risk objective rather than an unexplained black box.
5. **Robust optimisation:** parameter randomisation, environment-level risk aggregation and held-out model families.
6. **Risk management:** terminal P&L, hedge error, turnover, proportional costs, tail risk and worst-environment performance.
7. **Scientific practice:** explicit hypotheses, frozen stress tests, paired experiments, uncertainty estimates and honest null results.
8. **Software engineering:** modular design, validated configurations, tests, CI, deterministic smoke runs and reproducible reports.

This project is intended to replace the inaccessible **Deep Hedging of Barrier Options** project on the CV. It should be a new and stronger implementation rather than a recreation of unsupported results.

## 2. Why simulation is appropriate

Synthetic data are not a weakness when the research question concerns hedging, model risk and controlled stress testing. Simulation provides:

- known ground-truth dynamics;
- controlled changes to volatility, correlation, jumps and transaction costs;
- arbitrarily large independent evaluation samples;
- rare stress events that may be absent from a short historical dataset;
- exact separation of training environments from held-out model families;
- complete public reproducibility without proprietary data licences.

The study becomes weak only if it trains and tests on the same model and then presents the result as historical market performance. This plan therefore makes out-of-model testing the central experiment.

## 3. Research contribution

The project should compare four conceptually different approaches:

1. **Classical model-based hedging:** a Black-Scholes barrier delta under an assumed constant volatility.
2. **Statistical/local-risk hedging:** a transparent rolling or state-bucketed minimum-variance hedge.
3. **Nominal deep hedging:** a policy trained under one fixed Heston environment.
4. **Robust deep hedging:** an otherwise comparable policy trained across a distribution of Heston parameters using an environment-aware robust risk objective.

All methods will be evaluated on:

- the nominal Heston environment;
- unseen Heston parameter combinations;
- Bates jump-diffusion environments never used for primary training;
- regime-switching volatility environments never used for primary training;
- cost and rebalance-frequency stresses.

An optional multi-model policy may later train on Heston and Bates together, but it must remain distinct from the primary parameter-robust policy so that genuine model-family extrapolation can be measured.

## 4. Primary hypotheses

Freeze exact tests and metrics before opening the final stress suite.

### H1: Nominal efficiency

The nominal deep hedge will reduce the chosen in-model training risk relative to classical barrier delta hedging under the fixed Heston training environment.

### H2: Parameter robustness

A policy trained with Heston parameter randomisation will reduce worst-environment 95% CVaR across held-out Heston parameter combinations relative to a nominal policy trained at a single calibration.

### H3: Model-family robustness

The parameter-robust policy will degrade less than the nominal policy when evaluated on previously unseen Bates jump and regime-switching environments.

### H4: Transaction-cost robustness

Any tail-risk improvement will remain after proportional transaction costs and will not be explained solely by substantially higher turnover.

### H5: Barrier proximity

Differences between strategies will be largest when the option is alive and the underlying is close to the knock-out barrier, where hedge ratios are unstable and discontinuous payoff risk is most material.

### Secondary hypotheses

- A CVaR-trained policy will sacrifice some mean or variance performance in exchange for better tail outcomes.
- Explicit access to instantaneous variance improves learned hedging under Heston but may reduce robustness when variance is noisy or latent.
- A no-trade band can improve net results under higher costs.
- Robust training may reduce nominal-environment performance while improving the worst-case frontier.
- Quasi-Monte Carlo and antithetic sampling can materially reduce pricing and evaluation uncertainty for a fixed compute budget.

Secondary hypotheses must be reported as exploratory unless explicitly included in the frozen hierarchy.

## 5. Definition of done

The project is CV-ready only when all of the following are true:

- Every stochastic generator has unit, moment and pricing validation.
- GBM vanilla-call pricing agrees with Black-Scholes within a predeclared Monte Carlo confidence interval.
- Heston European-call pricing agrees with an independent semi-analytic or trusted reference implementation.
- Bates jump counts, jump moments and risk-neutral drift compensation are tested.
- Barrier monitoring and knock-out state are tested on deterministic paths.
- The self-financing hedge P&L reconciles on hand-calculated examples.
- Initial trade, intermediate rebalancing, final liquidation and transaction costs are all included consistently.
- Classical benchmarks are implemented before neural policies.
- Nominal and robust policies use comparable capacity and training budgets.
- Training, confirmation and final stress environments are separated.
- The final stress suite is generated or opened only after research freeze.
- Identical simulated paths are used for paired strategy comparisons within each environment.
- Results report uncertainty across independent seeds or path clusters.
- Nominal, average-environment and worst-environment metrics are all shown.
- Failure cases and null results are documented.
- The complete small-data workflow runs in GitHub Actions.
- The full experiment can be reproduced from versioned configurations and manifests.
- A formal LaTeX research report is generated from committed result artifacts.
- Every number placed on the CV is traceable to the tagged final release.

## 6. Scope

### 6.1 Primary derivative

A zero-rebate, discretely monitored up-and-out European call:

```text
payoff = max(S_T - K, 0) * 1{max over monitoring times S_t < H}
```

Initial normalised contract:

- `S0 = 100`
- `K = 100`
- `H = 120`
- `T = 0.25` years
- `r = 0` in the first reference implementation
- `q = 0`

These initial values are engineering defaults, not final research parameters. The final contract grid should include a small number of barrier distances, strikes or maturities chosen before confirmation.

### 6.2 Control derivative

A European call with the same `S0`, `K` and `T`. It should demonstrate that:

- the simulator and P&L recover expected Black-Scholes behaviour under GBM;
- learned strategies do not appear superior because of an accounting or implementation error;
- barrier-specific conclusions disappear or weaken when the discontinuity is removed.

### 6.3 Hedge instrument

The underlying asset only, plus a cash account accruing at the configured risk-free rate. No options are used as hedge instruments in the core project.

### 6.4 Rebalancing

Candidate grids:

- 21 steps over three months;
- 63 steps over three months;
- 126 steps as a numerical sensitivity or optional extension.

Choose one primary grid and retain the others for robustness. More frequent rebalancing is not automatically better once costs are applied.

### 6.5 Non-goals

- No historical profitability claim.
- No calibration to proprietary option data in the core project.
- No live trading or broker integration.
- No attempt to model the complete limit order book.
- No permanent market impact in the first version.
- No reinforcement-learning environment requiring exploration; the primary learned hedge is trained directly through differentiable terminal P&L.
- No recurrent or transformer architecture until a small feed-forward policy is complete.
- No rough-volatility model in the minimum viable project.
- No C++ component added only for CV keywords; the spot-perpetual project already demonstrates C++ optimisation.
- No tuning on the final stress suite.
- No performance number selected retrospectively because it looks impressive.

## 7. Research foundations

The implementation should be informed by, but not copy code from:

- Heston, **A Closed-Form Solution for Options with Stochastic Volatility**.
- Bates, **Jumps and Stochastic Volatility: Exchange Rate Processes Implicit in Deutsche Mark Options**.
- Andersen, **Efficient Simulation of the Heston Stochastic Volatility Model**.
- Broadie, Glasserman and Kou, work on discrete barrier monitoring corrections.
- Rockafellar and Uryasev, **Optimization of Conditional Value-at-Risk**.
- Buehler et al., **Deep Hedging**: <https://arxiv.org/abs/1802.03042>
- Gierjatowicz et al., **Robust Pricing and Hedging via Neural SDEs**: <https://arxiv.org/abs/2007.04154>

Create `docs/references.md` with exact citations, links and a short note explaining how each source informs the implementation.

## 8. Mathematical environment

### 8.1 GBM reference model

Under the risk-neutral measure:

```text
dS_t / S_t = (r - q) dt + sigma dW_t
```

Use exact lognormal transitions. GBM is a validation environment and classical baseline, not the primary research generator.

### 8.2 Heston model

```text
dS_t / S_t = (r - q) dt + sqrt(v_t) dW_t^S
dv_t = kappa(theta - v_t) dt + xi sqrt(v_t) dW_t^v
corr(dW_t^S, dW_t^v) = rho
```

Required parameters:

- initial variance `v0`;
- mean-reversion speed `kappa`;
- long-run variance `theta`;
- volatility of variance `xi`;
- spot/variance correlation `rho`.

Use Andersen's quadratic-exponential scheme as the primary discretisation after validating a simpler full-truncation Euler reference. QE implementation details, branches and numerical thresholds must be documented and tested.

The training distribution may include parameter sets that violate the Feller condition if the simulation scheme remains stable. Report the proportion and do not silently project parameters back into the condition.

### 8.3 Bates jump-stochastic-volatility model

Add a compound Poisson jump component to the Heston spot process:

```text
dS_t / S_t = (r - q - lambda * k_jump) dt
              + sqrt(v_t) dW_t^S
              + (J - 1) dN_t
```

where log jump sizes are normally distributed and the drift compensator preserves the risk-neutral expectation.

Test:

- Poisson jump-count distribution;
- jump-size mean and variance;
- drift compensation;
- limiting behaviour as jump intensity approaches zero;
- reproducibility under fixed random drivers.

Bates is excluded from primary nominal and Heston-domain-randomised training. It is an unseen model family for evaluation.

### 8.4 Regime-switching stress model

Use a transparent two-state Markov regime process. Candidate regime-dependent quantities include:

- long-run variance;
- volatility of variance;
- correlation;
- jump intensity, only in a later extension.

The primary regime-switching stress should remain jump-free so that jump and regime misspecification can be separated.

Freeze:

- transition matrix;
- initial regime distribution;
- low- and high-volatility parameter sets;
- whether the regime is observed by the policy.

The core learned policies should not observe the latent regime label.

### 8.5 Optional rough Bergomi extension

Rough Bergomi may be added only after the full core study is complete. It would provide an additional unseen volatility-memory structure, but it is not required for CV readiness.

## 9. Parameter environments

Do not train on one arbitrary parameter vector and call the result robust.

### 9.1 Nominal Heston environment

Begin engineering validation with a conventional parameter set such as:

```text
v0    = 0.04
kappa = 2.0
theta = 0.04
xi    = 0.50
rho   = -0.70
```

This is provisional. Before confirmation, record the final nominal parameters and their rationale.

### 9.2 Heston training distribution

Define bounded distributions over economically meaningful ranges, for example:

```text
sqrt(v0)       roughly 12% to 35%
sqrt(theta)    roughly 12% to 35%
kappa          roughly 0.5 to 5.0
xi             roughly 0.20 to 1.00
rho            roughly -0.90 to -0.20
```

The final ranges must be justified from literature or broad stylised facts and frozen before confirmation. Avoid ranges selected to manufacture a preferred result.

Sample parameters at the environment or mini-batch level, not independently at every time step.

### 9.3 Held-out Heston environments

Create:

- interpolation cases inside the training ranges but not used during optimisation;
- corner cases combining difficult parameter values;
- extrapolation cases modestly outside one training boundary;
- Feller-satisfying and Feller-violating cases.

### 9.4 Bates stress environments

Vary independently:

- jump intensity;
- mean log-jump size;
- jump-size volatility;
- Heston background parameters.

Include negative jump skew and at least one symmetric-jump control. Do not include the final Bates parameter combinations in training.

### 9.5 Regime-switching environments

Vary:

- regime persistence;
- low/high variance ratio;
- time spent in the stressed regime;
- whether the transition occurs early or near expiry.

Exact final combinations should be generated after research freeze from a deterministic seed and saved to the final manifest.

## 10. Transaction-cost model

Use proportional costs on changes in the underlying hedge:

```text
cost_t = cost_rate * S_t * abs(h_t - h_previous)
```

Include:

- initial hedge establishment;
- every rebalance;
- final hedge liquidation;
- position scaling and units;
- optional interest on the cash account.

Candidate one-way cost rates:

- 0 bps;
- 1 bp;
- 5 bps;
- 10 bps.

Choose one central rate before confirmation. Retain the full grid as a robustness analysis.

Market impact and bid-ask asymmetry are stretch extensions. Do not describe proportional cost as a complete execution model.

## 11. Hedging P&L and loss definitions

This section must be implemented and tested before any machine learning.

### 11.1 Self-financing wealth

For a short option, let:

- `p0` be initial premium received;
- `h_t` be underlying units held after rebalancing at time `t`;
- `B_t` be the cash account;
- `C_t` be transaction cost;
- `X_T` be the option payoff.

The terminal hedging P&L should reconcile as:

```text
terminal_pnl = initial_premium
               + cumulative_trading_gains
               + cash_interest
               - cumulative_transaction_costs
               - payoff
```

Implement the self-financing recursion rather than only using a collapsed formula. Check the collapsed identity as a regression test.

### 11.2 Initial premium conventions

Report two related experiments:

1. **Hedge-only dispersion:** subtract or centre the environment-specific expected unhedged liability so strategies are compared on residual dispersion rather than pricing bias.
2. **Total seller loss:** use a common premium calculated under the nominal Heston pricing model, so out-of-model evaluation includes both valuation and hedging model risk.

The primary strategy comparison should focus on hedge-only loss; the common-premium result should be an important secondary model-risk analysis.

Do not give each strategy a retrospectively chosen premium that removes its own losses.

### 11.3 Loss orientation

Define loss consistently as:

```text
loss = -terminal_pnl
```

Higher values are worse. Unit-test all risk metrics using this convention.

### 11.4 Normalisation

Report currency-normalised or `S0`-normalised results alongside raw units. Do not mix results with different contract notionals.

## 12. Barrier monitoring

### Core convention

Use discrete monitoring at the simulated hedge/monitoring dates. The option is knocked out when `S_t >= H` at any monitoring time.

The policy state must include an alive/knocked-out indicator. After knock-out:

- target hedge should move to zero;
- liquidation costs should be applied;
- no further option liability remains;
- unnecessary later trading should be penalised or prevented.

### Monitoring robustness

Compare at least two monitoring/rebalance frequencies. Separate:

- discretisation effects on the option payoff;
- additional transaction costs from more frequent hedging.

### Optional continuous-monitoring approximation

Add Brownian-bridge crossing corrections only after the discrete project is complete. Under stochastic volatility, document the local approximation and validate convergence rather than treating it as exact.

## 13. Classical and statistical benchmarks

All benchmarks must share the same paths, payoff convention, cost model and position constraints.

### Strategy 0: no hedge

Provides scale and pricing-bias context.

### Strategy 1: vanilla Black-Scholes delta

Use the vanilla call delta while ignoring the barrier. This intentionally naive benchmark shows the value of accounting for path dependency.

### Strategy 2: Black-Scholes barrier delta

Implement or independently validate a continuous-monitoring Black-Scholes up-and-out call price and delta. If the primary payoff is discretely monitored, state the mismatch and treat it as realistic model error.

Possible implementation routes:

- closed-form barrier formula with finite-difference delta validation;
- one-dimensional finite-difference PDE with an absorbing barrier;
- trusted external reference used only for validation.

Use a frozen volatility input rule, such as the nominal long-run volatility or current instantaneous variance. Report both only if predeclared.

### Strategy 3: local minimum-variance hedge

Estimate a transparent state-dependent hedge on training simulations. Candidate basis:

- time to maturity;
- log moneyness;
- distance to barrier;
- current variance;
- alive flag;
- Black-Scholes barrier delta;
- gamma or vega proxy.

Fit a ridge regression or state-bucketed regression to minimise one-step option-liability variance. Use chronological simulation-time logic and independent paths for fitting and evaluation.

### Optional Strategy 4: Heston model delta

Add only if it can be implemented credibly through:

- a validated two-dimensional PDE;
- a validated conditional-pricing surrogate with automatic differentiation;
- nested/common-random-number Monte Carlo with controlled numerical error.

It is not required for the minimum viable project. Do not label a noisy bump-and-revalue estimate as a precise Heston delta without error analysis.

## 14. Learned hedge formulation

### 14.1 Direct differentiable policy optimisation

The policy outputs a target hedge position at each rebalance time. Simulated market paths are exogenous; terminal wealth is differentiable with respect to policy outputs.

This is direct stochastic optimisation, not a generic model-free reinforcement-learning exercise. Do not introduce PPO, replay buffers or value networks without a demonstrated need.

### 14.2 Policy state

Core inputs:

- normalised log spot or log moneyness;
- distance to barrier;
- time to maturity;
- current variance, when treated as observable;
- alive flag;
- previous hedge position;
- transaction-cost rate;
- optional nominal barrier delta as a residual-policy anchor.

Use dimensionless inputs where possible. Fit scalers on training distributions only, or use analytically defined normalisation.

### 14.3 Policy output

Use a bounded target position:

```text
h_t = h_max * tanh(raw_output)
```

Candidate `h_max` should cover sensible deltas without allowing extreme leverage. Freeze it before confirmation and report how often the bound is active.

### 14.4 Architecture

Begin with a small shared feed-forward network:

- 2 or 3 hidden layers;
- 32 to 128 units per layer;
- smooth activation such as SiLU or tanh;
- optional time embedding;
- identical architecture for nominal and robust policies.

An optional residual form can output a correction to barrier delta rather than the entire hedge. Compare direct and residual forms only on development data.

### 14.5 Time sharing

Either:

- use one network shared across time with time-to-maturity as input; or
- use a small separate network per time step.

The shared network is preferred for compactness and robustness. Do not use a recurrent network in the first version.

## 15. Risk objectives

### 15.1 CVaR

For loss `L` and confidence level `alpha = 0.95`, implement the Rockafellar-Uryasev form:

```text
CVaR_alpha(L) = min_eta [eta + E(max(L - eta, 0)) / (1 - alpha)]
```

Optimise `eta` jointly or with a stable batch estimator. Test the implementation against hand-calculated discrete distributions.

### 15.2 Nominal policy objective

Train on the fixed nominal Heston environment using one frozen objective, for example:

```text
objective = CVaR_95(loss)
```

An optional small mean-loss penalty may stabilise training but must be declared and applied consistently.

### 15.3 Parameter-robust objective

Each training update should contain several independently sampled Heston environments. Calculate risk by environment and aggregate using a smooth worst-group objective:

```text
robust_risk = logsumexp(beta * environment_CVaRs) / beta
```

or a documented weighted worst-group alternative.

The robustness temperature `beta`, environment batch size and path count must be selected on development environments and frozen.

### 15.4 Fair comparison

Nominal and robust policies must have:

- the same architecture;
- comparable optimiser and update count;
- comparable total simulated-path budget;
- the same position constraints;
- the same loss convention;
- the same transaction-cost assumptions unless cost randomisation is an explicit experiment.

## 16. Simulation and variance reduction

### 16.1 Random drivers

Generate and version random seeds separately for:

- training;
- confirmation;
- final evaluation;
- numerical validation.

Within an environment, evaluate all strategies on identical paths for paired comparisons.

### 16.2 Antithetic sampling

Support antithetic Brownian and jump-size draws where valid. Quantify variance reduction on pricing estimates before making it the default.

### 16.3 Quasi-Monte Carlo

Use scrambled Sobol sequences as an optional or secondary engine. Validate:

- mapping from uniforms to correlated normals;
- dimensional ordering;
- repeatability by scramble seed;
- error estimates across independent scrambles;
- handling of Poisson jumps.

Quasi-Monte Carlo should not be used during early debugging because pseudorandom reference simulations are easier to validate.

### 16.4 Common random numbers

Use common random numbers for:

- paired strategy comparisons;
- finite-difference Greeks;
- discretisation comparisons where paths can be coupled;
- nominal versus robust policy evaluation.

Do not reuse final-evaluation paths during training.

## 17. Numerical validation

### 17.1 GBM

- exact terminal mean and variance;
- path-step moments;
- Black-Scholes vanilla price;
- delta-hedging convergence as costs approach zero and steps increase;
- barrier price convergence across step counts;
- deterministic zero-volatility paths.

### 17.2 Heston

- non-negative variance behaviour;
- expected discounted spot martingale within confidence interval;
- empirical Brownian correlation;
- convergence across time-step refinements;
- QE versus full-truncation Euler comparison;
- European-call price versus semi-analytic Heston reference;
- behaviour as `xi -> 0` approaches a deterministic-variance limit.

### 17.3 Bates

- Poisson counts and jump moments;
- drift-compensated martingale check;
- convergence to Heston as jump intensity approaches zero;
- European-call price against an independent Fourier or high-precision reference where practical.

### 17.4 Regime switching

- transition frequencies versus the Markov matrix;
- regime occupancy;
- deterministic transition fixtures;
- correct parameter selection at each step;
- no accidental exposure of latent regime to policies that should not observe it.

### 17.5 Barrier

- exact payoff on hand-written paths;
- barrier hit at first, intermediate and final monitoring dates;
- equality convention at `S_t == H`;
- no revival after knock-out;
- correct hedge liquidation after knock-out;
- monitoring-frequency convergence.

## 18. Evaluation environments

### 18.1 Development suite

Use for implementation and hyperparameter selection:

- nominal Heston;
- a small set of in-range Heston variations;
- one disclosed Heston corner;
- one disclosed Bates environment;
- one disclosed regime environment;
- two transaction-cost rates.

### 18.2 Confirmation suite

Use once to choose between at most a few frozen candidate policies. It should contain:

- new Heston parameters;
- new Bates parameters;
- new regime-transition parameters;
- primary and stressed cost rates;
- primary and alternative rebalance frequency.

After confirmation, only demonstrated bug fixes or simplifications are allowed.

### 18.3 Final stress suite

Generate exact parameter combinations only after research freeze from a committed deterministic procedure and seed. Include:

- nominal Heston;
- Heston interpolation and corners;
- Heston extrapolation;
- low- and high-intensity Bates;
- negative jump stress;
- persistent high-volatility regime;
- late volatility-regime transition near expiry;
- central and stressed costs;
- at least two barrier distances or maturities if frozen in scope.

Write the generated environments to an immutable manifest before running strategies.

### 18.4 Optional adversarial search

After the frozen grid results, a bounded black-box search may look for parameters that maximise each strategy's CVaR. This is exploratory and must not replace the predeclared stress suite.

## 19. Experimental splits and leakage controls

Although paths are generated, experimental leakage is still possible.

- Training seeds never appear in confirmation or final evaluation.
- Final environment parameters are not used for architecture or hyperparameter selection.
- Normalisation statistics are derived from training distributions only.
- Pricing-surrogate training paths are distinct from policy evaluation paths.
- Classical benchmark parameters are frozen before final evaluation.
- The same final paths are used across strategies.
- A policy checkpoint is selected using confirmation risk only.
- No final metric is used for early stopping.
- Hyperparameter searches have a fixed budget and search space.
- Failed seeds are reported, not silently discarded.
- Final holdout access writes an audit entry containing time, commit and config hash.

## 20. Evaluation metrics

### 20.1 Primary metrics

- 95% CVaR of hedge-only loss.
- Worst-environment 95% CVaR.
- Mean 95% CVaR across environments.
- Standard deviation of terminal hedging P&L.
- RMSE of centred hedging error.
- Mean transaction cost.
- Mean hedge turnover.

### 20.2 Secondary metrics

- mean and median loss;
- 99% CVaR;
- maximum observed loss, clearly labelled sample-dependent;
- probability of loss exceeding a frozen threshold;
- interquartile range;
- policy position saturation rate;
- average absolute hedge;
- trade count or rebalance rate;
- metrics conditional on barrier distance;
- metrics conditional on whether the option ultimately knocks out.

### 20.3 Robustness score

Avoid inventing a composite headline unless necessary. Prefer reporting the full frontier:

- nominal performance;
- average stress performance;
- worst stress performance;
- turnover and cost.

If a robustness score is used, define it before confirmation and show its components.

## 21. Statistical inference

Simulation paths are independent within a configured generator, but environment and seed effects must still be respected.

- Use paired pathwise loss differences for strategies on identical paths.
- Calculate confidence intervals by paired bootstrap within environment.
- Repeat evaluation across multiple independent path seeds or Sobol scrambles.
- Report between-seed variability.
- For worst-environment metrics, bootstrap paths within each environment and propagate the maximum carefully.
- Report absolute differences and percentage differences.
- Predeclare one-sided or two-sided tests.
- Apply Holm correction to secondary pairwise comparisons if formal p-values are emphasised.

Large path counts can make tiny differences statistically significant. Discuss economic or risk relevance separately.

## 22. Reproducibility and research freeze

Before confirmation and final evaluation, create:

- `docs/research_freeze.md`;
- machine-readable `configs/final_experiment.yaml`;
- policy architecture hash;
- generator version and parameter-range hash;
- training seed manifest;
- confirmation checkpoint selection record;
- code commit hash;
- dependency lockfile hash.

The freeze must specify:

- contract grid;
- monitoring and rebalancing times;
- stochastic generators and schemes;
- nominal Heston parameters;
- Heston training distributions;
- final-suite generation procedure;
- transaction-cost scenarios;
- classical hedge conventions;
- policy state, output and architecture;
- position limits;
- training objectives;
- optimiser, learning-rate schedule and training budget;
- checkpoint rule;
- primary and secondary metrics;
- confidence-interval method;
- deterministic seeds.

Generate the final environment manifest only after the freeze file is committed.

## 23. Planned toolkit

- **Python 3.12+:** orchestration, numerical references and reporting.
- **PyTorch:** differentiable simulation batches, policy optimisation and automatic differentiation.
- **NumPy:** independent reference calculations.
- **SciPy:** integration, root finding and statistical utilities.
- **pandas or Polars:** result tables and experiment aggregation; choose one and justify it.
- **statsmodels:** optional regression diagnostics for the minimum-variance hedge.
- **Matplotlib and seaborn:** publication figures.
- **pytest:** unit, numerical and regression tests.
- **Hypothesis:** property-based numerical and accounting tests.
- **Ruff and mypy:** linting and type checking.
- **Pydantic:** validated experiment configuration.
- **Typer:** command-line interface.
- **Docker:** reproducible CPU environment.
- **GitHub Actions:** deterministic smoke tests and a short training run.
- **LaTeX:** formal research report.

Optional:

- **QuantLib:** test oracle for selected vanilla/barrier prices, not required by the runtime.
- **JAX:** not necessary if PyTorch already provides automatic differentiation.

Do not list both JAX and PyTorch solely for keyword coverage.

## 24. Repository structure

```text
robust-barrier-hedging/
├── README.md
├── LICENSE
├── pyproject.toml
├── uv.lock
├── Dockerfile
├── Makefile
├── .gitignore
├── .pre-commit-config.yaml
├── .github/
│   └── workflows/
│       └── ci.yml
├── configs/
│   ├── smoke.yaml
│   ├── development.yaml
│   ├── confirmation.yaml
│   ├── final_experiment.yaml
│   └── environments/
│       ├── nominal_heston.yaml
│       ├── heston_training_ranges.yaml
│       └── final_manifest.yaml
├── data/
│   ├── fixtures/                 # committed deterministic paths
│   └── generated/                # ignored large simulation outputs
├── docs/
│   ├── research_design.md
│   ├── research_freeze.md
│   ├── mathematical_specification.md
│   ├── pnl_accounting.md
│   ├── simulator_validation.md
│   ├── references.md
│   ├── limitations.md
│   └── decision_log.md
├── paper/
│   ├── main.tex
│   ├── references.bib
│   ├── sections/
│   ├── figures/
│   └── tables/
├── reports/
│   ├── validation/
│   ├── development/
│   ├── confirmation/
│   └── final/
├── scripts/
│   └── reproduce.sh
├── src/
│   └── robust_hedging/
│       ├── cli.py
│       ├── config.py
│       ├── logging.py
│       ├── random.py
│       ├── models/
│       │   ├── base.py
│       │   ├── gbm.py
│       │   ├── heston_euler.py
│       │   ├── heston_qe.py
│       │   ├── bates.py
│       │   └── regime_switching.py
│       ├── derivatives/
│       │   ├── contracts.py
│       │   ├── vanilla.py
│       │   ├── barrier.py
│       │   └── monitoring.py
│       ├── pricing/
│       │   ├── black_scholes.py
│       │   ├── barrier_bs.py
│       │   ├── heston_fourier.py
│       │   ├── monte_carlo.py
│       │   └── greeks.py
│       ├── hedging/
│       │   ├── accounting.py
│       │   ├── costs.py
│       │   ├── base.py
│       │   ├── no_hedge.py
│       │   ├── vanilla_delta.py
│       │   ├── barrier_delta.py
│       │   └── minimum_variance.py
│       ├── policies/
│       │   ├── network.py
│       │   ├── state.py
│       │   ├── nominal.py
│       │   └── robust.py
│       ├── training/
│       │   ├── objectives.py
│       │   ├── cvar.py
│       │   ├── environment_sampler.py
│       │   ├── trainer.py
│       │   └── checkpoints.py
│       ├── evaluation/
│       │   ├── environments.py
│       │   ├── engine.py
│       │   ├── metrics.py
│       │   ├── inference.py
│       │   └── robustness.py
│       └── reporting/
│           ├── figures.py
│           ├── tables.py
│           └── report.py
└── tests/
    ├── unit/
    ├── numerical/
    ├── accounting/
    ├── integration/
    ├── regression/
    └── leakage/
```

Keep production logic out of notebooks. If notebooks are used, they should only call package functions for exploration.

## 25. Canonical simulation output

Avoid storing every full-scale path unless necessary. Define a standard in-memory batch:

| Field | Shape | Meaning |
|---|---|---|
| `times` | `[steps + 1]` | Simulation dates |
| `spot` | `[paths, steps + 1]` | Underlying paths |
| `variance` | `[paths, steps + 1]` | Variance paths or constant variance |
| `alive` | `[paths, steps + 1]` | Barrier survival state |
| `regime` | optional `[paths, steps + 1]` | Hidden regime, evaluation only |
| `jump_count` | optional `[paths, steps]` | Bates jump counts |
| `payoff` | `[paths]` | Terminal derivative payoff |
| `environment_id` | scalar/vector | Parameter-environment identifier |
| `seed_id` | scalar | Random-stream identifier |

The policy must not receive fields prohibited by the experiment, such as future path information or a latent regime label.

## 26. Implementation phases

### Phase 0: Research specification and accounting reference

**Build:** repository scaffold, configurations, GBM exact simulator, vanilla call payoff, no-hedge strategy, self-financing accounting and transaction-cost module.

**Validate:** hand-calculated deterministic price paths, long/short sign conventions, initial hedge, rebalance, cash interest and liquidation.

**Exit criterion:** all accounting tests pass and `docs/pnl_accounting.md` contains equations matching the implementation.

### Phase 1: Black-Scholes validation laboratory

**Build:** Black-Scholes price/Greeks, exact GBM paths, vanilla delta hedge, Monte Carlo pricing and confidence intervals.

**Validate:** option price, discounted martingale, hedge convergence, cost effects and common-random-number comparisons.

**Exit criterion:** GBM vanilla results agree with analytic expectations within frozen tolerances.

### Phase 2: Barrier payoff and classical delta

**Build:** barrier contract, discrete monitoring, knock-out state, hedge liquidation, Black-Scholes barrier price/delta reference and barrier-specific reports.

**Validate:** deterministic barrier paths, finite-difference delta and monitoring-frequency convergence.

**Exit criterion:** barrier logic and classical benchmark pass numerical and accounting tests.

### Phase 3: Heston simulators

**Build:** full-truncation Euler reference, QE production simulator, parameter validation and Heston semi-analytic European pricer.

**Validate:** moments, correlation, martingale, European prices and time-step convergence.

**Exit criterion:** documented validation report with tolerances and no unresolved material simulator defect.

### Phase 4: Bates and regime-switching stress generators

**Build:** Bates jumps with compensation and two-state regime-switching Heston.

**Validate:** jump distribution, limiting cases, transition frequencies, martingale and deterministic fixtures.

**Exit criterion:** both unseen generator families pass validation before any final stress results are produced.

### Phase 5: Minimum-variance hedge

**Build:** state features, training-path regression, ridge selection on development paths and state-dependent hedge evaluation.

**Validate:** no leakage, coefficient stability, common evaluation population and comparison with simple deltas.

**Exit criterion:** a complete transparent benchmark table across disclosed development environments.

### Phase 6: Nominal neural hedge

**Build:** policy state, bounded feed-forward network, CVaR objective, trainer, checkpoints and deterministic smoke training.

**Validate:** gradient flow, loss orientation, cost gradients, position bounds, overfit-to-small-batch diagnostic and independent evaluation.

**Exit criterion:** stable training across several seeds and a documented comparison with classical hedges on nominal/development environments.

### Phase 7: Parameter-robust neural hedge

**Build:** Heston environment sampler, multi-environment batches and smooth worst-group CVaR objective.

**Validate:** sampled parameter distribution, equal compute budget, environment-level risks and deterministic test configurations.

**Exit criterion:** nominal and robust policies are directly comparable and evaluated on the same disclosed development suite.

### Phase 8: Development studies

Select:

- architecture within the fixed small search space;
- direct versus residual policy form;
- observable-variance specification;
- robust-risk temperature;
- learning rate and training duration;
- central transaction cost;
- primary rebalance frequency.

Limit the number of candidate trials and log all results, including failed runs.

### Phase 9: Confirmation and research freeze

Run the candidate policies on the confirmation suite once. Choose the final checkpoint and simplify unstable components. Freeze the full design in `docs/research_freeze.md` and `configs/final_experiment.yaml`.

### Phase 10: Generate final stress manifest

Use the committed deterministic generator and seed to create exact final Heston, Bates and regime environments. Commit the manifest before evaluating any policy.

### Phase 11: Final evaluation

Run every frozen strategy on identical final paths. Generate primary metrics, paired confidence intervals, cost/turnover analysis and conditional barrier-proximity results. Do not tune afterward.

### Phase 12: Optional extensions

Only after final core evaluation:

- mixed Heston/Bates training;
- rough Bergomi stress;
- Brownian-bridge monitoring;
- stochastic transaction costs;
- variance treated as latent/noisy;
- Heston PDE or surrogate delta;
- autocallable payoff.

Clearly separate extension results from the frozen primary study.

### Phase 13: Research paper and GitHub polish

Produce the final README, LaTeX report, architecture diagram, validation report, result tables, limitations, commands, CI badges and CV bullet source file.

## 27. Test plan

### Accounting tests

- zero hedge and zero payoff;
- one buy-and-hold hedge;
- two rebalances with known prices;
- initial and final transaction costs;
- cash accrual at nonzero rate;
- long/short symmetry before costs;
- loss equals negative P&L;
- barrier knock-out followed by immediate liquidation;
- no costs when target and previous hedge match.

### Generator tests

- deterministic zero-volatility GBM;
- GBM terminal moments;
- correlated normal construction;
- Heston variance non-negativity;
- QE branch coverage;
- Heston limiting cases;
- Bates zero-intensity equivalence to Heston;
- jump count and size moments;
- regime transition matrix recovery;
- identical seed reproducibility;
- different seed independence checks.

### Pricing tests

- Black-Scholes reference values;
- put-call parity if puts are implemented;
- analytic versus finite-difference Greeks;
- barrier price bounds;
- barrier price decreases as barrier approaches spot;
- barrier price approaches vanilla price as barrier becomes remote;
- Monte Carlo confidence interval covers analytic reference at expected frequency in a repeated test fixture;
- Heston Fourier reference regression values.

### Policy tests

- correct state dimensions and normalisation;
- no future features;
- position output respects bounds;
- knocked-out state targets zero hedge;
- transaction-cost gradient has expected sign;
- CVaR implementation on hand-calculated loss vectors;
- robust objective approaches max as temperature increases;
- checkpoint restoration reproduces output;
- nominal and robust parameter counts match.

### Evaluation tests

- strategies receive identical paths;
- metrics use the same sample;
- paired differences have correct orientation;
- CVaR and quantiles match manual examples;
- worst-environment selector works;
- confidence intervals are deterministic under a fixed bootstrap seed;
- final suite cannot be loaded without explicit unlock;
- final run records configuration and commit hashes.

### Regression tests

- small reference experiments produce numerically stable prices and metrics;
- report table schemas do not change silently;
- material config changes alter the experiment hash;
- `make reproduce-smoke` succeeds on CPU within the CI time budget.

## 28. Reporting plan

### Validation figures

1. Monte Carlo price convergence for GBM vanilla and barrier options.
2. Heston QE versus Euler discretisation convergence.
3. Heston European-call price error versus semi-analytic benchmark.
4. Bates jump-count and jump-size diagnostics.
5. Regime occupancy and transition diagnostics.

### Research figures

1. Example Heston, Bates and regime-switching paths.
2. Barrier-option hedge ratios against spot/barrier distance.
3. Terminal P&L distributions by strategy in the nominal environment.
4. CVaR by held-out environment.
5. Nominal-versus-worst-case risk frontier.
6. Turnover-versus-CVaR frontier across costs.
7. Conditional performance by barrier distance.
8. Performance conditional on knock-out versus survival.
9. Policy degradation from Heston to Bates/regime environments.
10. Results across independent training seeds.

### Core tables

1. Generator parameters and validation results.
2. Strategy definitions and parameter counts.
3. Nominal-environment performance.
4. Held-out Heston performance.
5. Bates and regime-switching performance.
6. Worst-environment CVaR with confidence intervals.
7. Transaction costs and turnover.
8. Robustness by monitoring frequency and contract specification.

Every table must state path count, seed count, cost rate, monitoring frequency, premium convention and whether it is development, confirmation or final.

## 29. Formal paper outline

```text
Title
Abstract
1. Introduction and research question
2. Barrier option and hedging problem
3. GBM, Heston, Bates and regime-switching models
4. Simulation schemes and numerical validation
5. Classical and minimum-variance hedges
6. Nominal and robust neural hedge objectives
7. Experimental design and held-out stress tests
8. Results
9. Robustness and limitations
10. Conclusion
Appendices: formulas, parameter grids, architecture, extra tests, reproduction
```

The paper must distinguish:

- pricing-model assumptions;
- real-world-style stress scenarios;
- hedge-only error;
- valuation-plus-hedging loss;
- in-model versus out-of-model evaluation.

## 30. Limitations that must be discussed

- All primary results are generated experiments, not historical market performance.
- Parameter ranges represent stylised environments rather than a unique market calibration.
- The underlying is assumed continuously tradable at the simulated price plus proportional cost.
- Market impact, discrete bid-ask dynamics and liquidity constraints are omitted.
- Variance may be observable to the policy even though it is latent in real markets; this requires a robustness check.
- Discrete barrier monitoring differs from continuously monitored contracts.
- A finite stress suite cannot prove robustness to all possible market dynamics.
- CVaR estimates require large tail samples and remain subject to Monte Carlo uncertainty.
- Neural training is non-convex and sensitive to seed and optimisation choices.
- Model randomisation can shift risk rather than uniformly improve every environment.
- Lower hedging CVaR does not imply a profitable option-selling strategy.

## 31. Common failure modes to avoid

- Training and testing only on the nominal Heston calibration.
- Calling parameter interpolation genuine model robustness.
- Including Bates in training and then presenting Bates as unseen.
- Using an incorrect drift in the Bates generator.
- Clipping Heston variance without documenting simulation bias.
- Comparing strategies on different paths.
- Omitting initial or terminal hedge transaction costs.
- Giving each strategy a retrospectively favourable initial premium.
- Ignoring the knocked-out state in the policy.
- Reporting only average P&L when the objective is tail risk.
- Reporting percentage improvements without absolute units.
- Selecting the best neural seed and hiding the others.
- Using more compute or a larger network for the robust policy than the nominal policy.
- Tuning on the final stress suite.
- Treating a finite sampled maximum as a formal worst-case guarantee.
- Describing synthetic results as historical or live trading results.
- Adding rough volatility, autocallables or a complex RL algorithm before the core study works.

## 32. Suggested commands

Exact names may evolve, but aim for:

```bash
uv sync
uv run robust-hedging validate-gbm --config configs/smoke.yaml
uv run robust-hedging validate-heston --config configs/development.yaml
uv run robust-hedging validate-bates --config configs/development.yaml
uv run robust-hedging price --config configs/development.yaml
uv run robust-hedging train-nominal --config configs/development.yaml
uv run robust-hedging train-robust --config configs/development.yaml
uv run robust-hedging evaluate --config configs/confirmation.yaml
uv run robust-hedging freeze --config configs/final_experiment.yaml
uv run robust-hedging generate-final-manifest --config configs/final_experiment.yaml
uv run robust-hedging evaluate-final --config configs/final_experiment.yaml --unlock-final
uv run robust-hedging build-report --run-id RUN_ID
uv run pytest
uv run ruff check .
uv run mypy src
```

Provide:

```bash
make reproduce-smoke
make test
make paper
```

The smoke workflow must be CPU-only and quick. Full training can support GPU acceleration but must not require it for correctness.

## 33. Versioning and experiment tracking

Use a lightweight immutable run manifest rather than adding a large experiment platform initially. Each run should record:

- run ID;
- timestamp;
- Git commit;
- dirty-worktree flag;
- dependency lock hash;
- full configuration;
- generator and environment hashes;
- seeds;
- device and numerical precision;
- training updates and simulated-path count;
- checkpoint hash;
- output table hashes.

Commit small result summaries, figures and manifests. Ignore large checkpoints and generated path arrays unless a final checkpoint is small enough and useful to release.

Tag the final release and ensure the paper reports the tag.

## 34. CV output targets

Do not use these as results. They illustrate what final artifacts should be capable of supporting.

### Project title

**Robust Hedging of Barrier Options Under Model Uncertainty**

### Toolkit line

`Python | PyTorch | Monte Carlo simulation | Heston/Bates models | CVaR optimisation | Quasi-Monte Carlo`

### Bullet templates

- Built and numerically validated a PyTorch Monte Carlo laboratory for up-and-out barrier options across GBM, Heston, Bates jump-diffusion and regime-switching volatility models, pricing European benchmarks within **[X]** of independent analytic or Fourier references.
- Trained nominal and parameter-robust neural hedges under proportional transaction costs, reducing worst-environment 95% CVaR by **[X]%** relative to Black-Scholes barrier delta across **[N]** held-out jump, volatility and correlation stresses.
- Designed paired common-random-number experiments over **[N] paths and M environments]**, quantifying the trade-off between nominal hedge error, tail risk and turnover with bootstrap confidence intervals and untouched model-family holdouts.

If robust training does not win, use honest wording such as:

- Found that parameter-randomised training improved held-out Heston CVaR but failed to generalise to unseen jump risk after costs, identifying the model-family boundary of the hedge's apparent robustness.

### CV evidence rule

Every metric must identify:

- simulation model families;
- whether environments were held out;
- transaction-cost assumption;
- path and seed count;
- final report table and release tag.

Never omit that the experiment is simulated when the context could imply market data.

## 35. Recommended work order for the new task

The new task should complete the following before any substantial neural training:

1. Repository and configuration scaffold.
2. Written research and accounting specifications.
3. Exact GBM simulator.
4. Black-Scholes vanilla price and delta.
5. Self-financing P&L and transaction-cost tests.
6. Vanilla delta-hedging convergence experiment.
7. Barrier payoff and deterministic monitoring tests.
8. Black-Scholes barrier benchmark.
9. Heston Euler and QE validation.
10. Bates and regime-generator validation.
11. Transparent minimum-variance hedge.
12. Nominal policy.
13. Robust policy.
14. Confirmation, freeze and final stress evaluation.

Do not skip directly to the neural network. A reliable simulator, pricing reference and P&L identity are the foundation of every later result.
