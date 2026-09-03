# Phase 10 final stress manifest

The deterministic generator and exact parameter rules were committed at
`9eeb18dac130537458e47a8ec3ae407baa028864` after the Phase 9 research freeze and
before the final manifest was generated. The generator uses NumPy PCG64 seed
20261401. It creates parameter and future-seed records only: Phase 10 simulated zero
paths and evaluated zero strategies.

## Immutable manifest

The generated manifest is `configs/final_stress_manifest.yaml`, stored as canonical
JSON (which is valid YAML). Its SHA-256 is
`9fc4958725496709bc6304ee3b384313e137b54204a4da61675eb7cac5d84b92`.
The generation audit is `reports/final_manifest_generation.json`. Regeneration is
refused when either artifact exists, and loading requires an explicit Phase 11 unlock
plus the expected hash.

The manifest contains 24 environments and three independent future path seeds per
environment:

| Category | Count |
|---|---:|
| Nominal Heston | 1 |
| Heston interpolation | 4 |
| Heston corners | 4 |
| Heston single-boundary extrapolation | 4 |
| Bates low intensity | 2 |
| Bates high intensity | 2 |
| Bates negative jump | 2 |
| Bates symmetric control | 1 |
| Persistent-high regime | 2 |
| Late-transition regime | 2 |

All environment IDs, 72 path seeds, and 24 bootstrap seeds are unique and their seed
namespaces are disjoint. Every interpolation lies strictly inside the training range;
every corner is on its bounds; and every extrapolation crosses exactly one boundary.
The Heston and Bates backgrounds include both Feller-satisfying and Feller-violating
cases. All Bates category-specific jump ranges and both regime specifications passed
their frozen invariants.

The manifest must be committed before Phase 11 starts. No metric, simulated payoff,
hedge position, or model ranking appears in this phase.
