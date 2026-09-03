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

Formal results pending.
