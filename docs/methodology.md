# Methodology

## Contract and accounting

The seller hedges a zero-rebate up-and-out call using stock and cash. The primary
contract has spot and strike 100, barrier 120, maturity 0.25 years, and zero rates
and dividends. The barrier is checked on each date of the 63-step grid. Reaching
or exceeding it eliminates the payoff. The stock position is then closed at the
observed price. A surviving call pays `max(S_T - K, 0)`.

The stock position chosen at one date earns the price change to the next date.
Each trade costs `cost_rate × spot × abs(change in position)`, including opening,
rebalancing and liquidation. At zero rates, seller loss is option payoff minus
initial premium minus stock gains plus trading costs. In the primary comparison,
all strategies receive the same sample-average payoff as the initial premium in
each path batch. This keeps valuation effects separate from hedge performance.

## Policies and training

At each date the neural network takes the current market and contract state and
outputs a stock holding bounded between −2 and 2. It uses the previous holding,
the cost rate and a reference Black–Scholes barrier delta, among other inputs.
The training code differentiates through the hedge accounting and optimises a
95% CVaR objective on terminal seller losses.

The nominal policy trains on a single fixed Heston model. The robust policy trains
on four Heston parameter settings and uses a smooth maximum of their CVaRs. Both
networks have two 32-unit hidden layers. The nominal policy observes simulated
variance and the selected robust policy masks it. The network inputs, training
objective and parameter sampling all differ across the two policies, so the
comparison measures the performance of the finished policies.

The four additional benchmarks are no hedge, vanilla Black–Scholes delta,
continuous-monitoring Black–Scholes barrier delta and a ridge minimum-variance
hedge fitted under nominal Heston. The analytic barrier delta gives an interpretable
reference for the discretely monitored contract.

## Evaluation

Bates jump-diffusion and regime-switching scenarios were excluded from training.
A separate confirmation set selected the robust policy. Both policies were then
frozen for final evaluation on 13 Heston, seven Bates and four volatility-regime
environments. Within each environment and setting, all strategies used the same
paths: three independent batches of 20,000 paths per environment.

95% CVaR is the average of the worst 5% of losses within an environment.
Worst-environment CVaR takes the maximum across environments. Mean-environment
CVaR weights the environments equally. The results include sensitivities to
costs, barrier level and monitoring frequency.

## Limitations

The stress scenarios are synthetic and use stylised parameters. Execution uses
simulated spot with proportional trading costs. Market impact, bid–ask dynamics
and liquidity constraints are outside the model. The final suite covers a finite
set of environments, and three seeds give limited resolution for bootstrap
intervals. The main conclusion concerns tail hedging risk under the tested
scenarios.

[Full result tables](final_result_tables.md) · [Experiment inputs](../configs/final_experiment.yaml) ·
[Run audit and data hashes](../reports/final/final_access.json) ·
[Archived research notes](https://github.com/matthewtichborne/Robust-Hedging-of-Barrier-Options-Under-Model-Uncertainty/tree/eda2c58cb7af9d710f2267346094a7f3812cdd03/docs)
