# Robust Hedging of Barrier Options

Can a neural hedge reduce tail losses on a barrier option when the market model is wrong?
This project compares a stock-only hedge trained on one Heston model with a neural
hedge trained across several Heston parameter settings.

## Result

| 95% CVaR of hedging losses | Fixed Heston neural | Robust neural |
| --- | ---: | ---: |
| Worst of 24 test environments | 12.7271 | **10.5461** |
| Average across test environments | **7.2909** | 7.4732 |

The robust hedge reduced worst-environment CVaR by **17.1%** and increased
average-environment CVaR by **2.5%**. It improved 7 of 24 environments, chiefly
the severe jump scenarios. The results measure hedging risk in simulation.

## Experiment

- **Contract:** Three-month, zero-rebate up-and-out call. The headline comparison
  uses a 63-step monitoring and hedging grid and 5-bp one-way stock trading costs.
- **Training:** Both neural policies choose a target stock position to control
  tail loss. The robust policy trains across four Heston parameter settings and
  puts more weight on settings with high CVaR.
- **Evaluation:** Six strategies trade on the same paths in each held-out Heston,
  Bates jump-diffusion and volatility-regime scenario. Benchmarks include no
  hedge, vanilla and barrier Black–Scholes deltas, and a ridge minimum-variance hedge.

[Methodology](docs/methodology.md) · [Full results](docs/final_result_tables.md) ·
[Research paper (PDF)](output/pdf/robust_barrier_hedging_report.pdf)

## Run locally

With Python 3.12+ and `uv`:

```bash
uv sync --extra dev
make test
make reproduce-smoke
```

`make reproduce-smoke` runs the CPU validation and development checks.
`make paper` rebuilds the paper from the archived results and requires `latexmk`.
