# Phase 9 confirmation and research freeze

The confirmation protocol, three candidates, twelve scenarios, seeds, path counts,
selection rule, and complete downstream research design were committed before any
confirmation path was simulated. Confirmation was then accessed exactly once at clean
commit `c5745fc48a691e218b9e5e474e340d17e07e8d07`. The durable machine-readable audit is
`reports/confirmation/phase_nine.json`; the command now refuses another run.

## Frozen confirmation design

Each candidate was trained on the same four sampled Heston environments, with 512
stored paths per environment, 128 paths per environment per update, one common model
seed, and 120 updates. Confirmation used three new environments—Heston, Bates, and
regime switching—crossed with 21 and 63 rebalances and 5 and 10-bp costs. Each of the
12 scenarios used 5,000 paths and the same paths for every candidate. Hedge-only loss
used the sample-mean premium convention.

Selection minimised worst-scenario 95% CVaR, then mean CVaR, then candidate ID. No
confirmation result was used to alter a candidate or metric.

## Result and simplification

| Candidate | Parameters | Training objective | Mean CVaR95 | Worst CVaR95 | Mean turnover | Mean cost | Max saturation |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 1,377 | 13.2568 -> 7.9106 | 7.0165 | 8.3930 | 1.1335 | 0.0869 | 0.0000 |
| full_marginal_composition | 4,801 | 13.2548 -> 7.7205 | 7.4291 | 7.9428 | 0.9188 | 0.0694 | 0.0000 |
| simplified_latent_beta2 | 1,377 | 13.5688 -> 7.9726 | 7.2811 | 7.8554 | 0.9056 | 0.0696 | 0.0000 |

All three training objectives decreased and all 36 scenario records were finite. The
baseline had the lowest mean confirmation CVaR, but the simplified candidate had the
lowest worst-scenario CVaR and therefore won the predeclared rule. Its worst scenario
was Bates with 21 rebalances and 10-bp cost. The full marginal composition was not
retained: removing its weakly supported architecture, learning-rate, zero-training-
cost, and frequency changes reduced parameter count by 71%, reduced mean turnover,
and improved worst CVaR. This is the allowed predeclared simplification, not a new
post-confirmation trial.

The selected checkpoint is
`artifacts/phase_nine_candidates/simplified_latent_beta2.pt`, SHA-256
`7758ce1764a295d1df566986781c8b17b240c6d4d890ca19a6a44293f706a8d6`.

The complete design is now frozen in `docs/research_freeze.md` and
`configs/final_experiment.yaml`. Phase 10 may generate the final manifest from the
committed recipe. Phase 9 did not generate or inspect that manifest or any final path.
