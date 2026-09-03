# Phase 8 bounded development study

This specification was frozen before the formal Phase 8 run. It uses only the five
already disclosed development environments. No confirmation environment, final
stress manifest, final path, or final metric exists or is inspected in this phase.

## Frozen candidate set

The baseline is the Phase 7 robust policy: a shared direct two-layer 32-unit SiLU
network, observable variance, `beta = 1`, learning rate `0.002`, 120 updates, 5-bp
training costs, and 21 rebalancing steps. Nine alternatives change exactly one factor:

- two 64-unit layers;
- a residual correction to barrier delta;
- latent variance;
- `beta = 0.5` and `beta = 2`;
- learning rate `0.001`;
- 80 updates;
- zero training costs;
- 63 rebalancing steps.

This is a hard cap of ten trials. All completed and failed trials are logged. There is
no adaptive follow-up search.

## Frozen populations and selection

Every trial uses the same model seed, four sampled Heston parameter environments,
environment path seeds, and environment-specific evaluation seeds. Training uses 256
stored paths per Heston environment and draws 64 per environment per update. Every
policy is evaluated at the central 5-bp cost on 2,000 common paths in each disclosed
development environment.

Within each one-factor comparison, the selected trial is the one with the lowest
worst 95% CVaR over the five environments. The baseline participates in every
comparison; the beta comparison includes both beta alternatives. The phase passes if
at least eight trials complete, all completed metrics are finite, every factor has an
available selection, and every run is recorded. Selection is a Phase 9 candidate
input, not confirmation evidence.

## Frozen results

The formal run passed on 2026-09-03. All ten trials completed, all metrics were finite,
and no failed run was omitted. The table reports 95% CVaR at the fixed 5-bp evaluation
cost. `Worst` is the selection statistic.

| Trial | Params | Train objective | Nominal | In-range | Corner | Bates | Regime | Mean | Worst | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1,377 | 11.4942 -> 5.2926 | 5.0602 | 5.2470 | 6.7054 | 6.3325 | 5.5310 | 5.7752 | 6.7054 | 1.2406 |
| architecture_64 | 4,801 | 11.4942 -> 5.2695 | 5.1559 | 5.2266 | 5.3802 | 6.4739 | 5.3979 | 5.5269 | 6.4739 | 1.2706 |
| residual | 1,377 | 7.9398 -> 4.5769 | 4.5537 | 3.7473 | 6.6357 | 9.4002 | 5.0871 | 5.8848 | 9.4002 | 2.5979 |
| variance_hidden | 1,377 | 11.4942 -> 5.0531 | 4.8802 | 5.0811 | 5.3316 | 6.0893 | 5.3773 | 5.3519 | 6.0893 | 1.2453 |
| beta_0_5 | 1,377 | 11.2305 -> 5.5958 | 5.4738 | 5.4091 | 6.9529 | 6.8357 | 5.6194 | 6.0582 | 6.9529 | 1.3043 |
| beta_2 | 1,377 | 11.8147 -> 5.5416 | 5.4860 | 5.9890 | 5.9875 | 6.1827 | 5.9778 | 5.9246 | 6.1827 | 1.0607 |
| learning_rate_0_001 | 1,377 | 11.4942 -> 5.8859 | 5.8590 | 5.9484 | 6.6425 | 6.4504 | 6.0790 | 6.1958 | 6.6425 | 1.0207 |
| updates_80 | 1,377 | 11.4942 -> 5.8323 | 5.6590 | 5.4626 | 8.6648 | 6.6253 | 6.0368 | 6.4897 | 8.6648 | 1.1604 |
| train_cost_zero | 1,377 | 11.4942 -> 5.5234 | 5.4967 | 5.9572 | 5.9588 | 6.1963 | 5.9862 | 5.9190 | 6.1963 | 1.0907 |
| steps_63 | 1,377 | 11.6005 -> 5.6309 | 5.4377 | 5.5498 | 6.5875 | 6.6911 | 5.7499 | 6.0032 | 6.6911 | 1.3397 |

The marginal selections are `architecture_64`, direct policy form (`baseline`),
`variance_hidden`, `beta_2`, `learning_rate_0_001`, 120 updates (`baseline`),
`train_cost_zero`, and `steps_63`. The central evaluation cost remains 5 bps; the
zero-cost result selects a training assumption, not a zero-cost reporting scenario.

These marginal winners must not be read as a tested joint configuration. In
particular, the residual form had the best in-range Heston CVaR but a Bates tail loss
of 9.4002, and several selections beat the baseline worst CVaR only narrowly. Phase 9
must construct, simplify, and confirm a candidate once; Phase 8 provides no
confirmation or final evidence.
