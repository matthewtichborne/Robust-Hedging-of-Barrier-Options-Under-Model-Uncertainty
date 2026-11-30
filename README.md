# Robust Hedging of Barrier Options

Can a neural hedge reduce tail losses when the market model is wrong? This project
hedges a three-month up-and-out call using stock and cash, with proportional trading
costs. It compares training on fixed Heston dynamics with training across several
Heston parameter settings.

## Main result

| 95% CVaR of seller losses across 24 held-out environments | Fixed Heston neural | Robust neural |
| --- | ---: | ---: |
| Worst environment | 12.7271 | **10.5461** |
| Average environment | **7.2909** | 7.4732 |

The robust hedge reduced worst-environment CVaR by **17.1%** and raised
average-environment CVaR by **2.5%**. It improved 7 of 24 environments, chiefly the
severe jump scenarios. These figures measure tail hedging risk in simulation. The
comparison is between two finished policies with equal network size and different
training objectives and variance inputs.

[Research paper (PDF)](https://github.com/matthewtichborne/Robust-Hedging-of-Barrier-Options-Under-Model-Uncertainty/blob/v1.0.0/output/pdf/robust_barrier_hedging_report.pdf) ·
[Frozen results](https://github.com/matthewtichborne/Robust-Hedging-of-Barrier-Options-Under-Model-Uncertainty/blob/v1.0.0/docs/final_result_tables.md) ·
[Full experiment and reproduction instructions](https://github.com/matthewtichborne/Robust-Hedging-of-Barrier-Options-Under-Model-Uncertainty/tree/v1.0.0)

## Try the demo

From a checkout with Python 3.12+:

```bash
python -m pip install -e .
robust-hedging
```

The CPU demo trains two fresh neural hedges on small batches and tests them on the
same new Heston and Bates paths. It reports seller-loss CVaR alongside an unhedged
position and a Black–Scholes barrier delta. Both demo policies mask instantaneous
variance. Use the tagged experiment for the 24-environment result above.

The core workflow lives in [contract and payoff](src/robust_hedging/contract.py),
[hedge accounting](src/robust_hedging/accounting.py),
[neural training](src/robust_hedging/training.py) and
[the demo](src/robust_hedging/cli.py).

To run the tests, install with `python -m pip install -e '.[dev]'` and run
`python -m pytest`.
