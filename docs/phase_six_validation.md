# Phase 6 nominal neural hedge

This smoke specification and every pass criterion below were frozen before formal
training. It uses disclosed development environments only; it is not confirmation or
final evaluation.

## Frozen policy and objective

The policy is one time-shared feed-forward network with two 32-unit SiLU hidden layers.
It has eight analytically normalised causal inputs: current log moneyness, current
barrier distance, time remaining, observable current variance, alive state, previous
hedge, cost rate, and the frozen Black--Scholes barrier delta. It outputs a direct
target position bounded by `2 * tanh(raw)` and is forced to zero after knock-out.

The exogenous Heston paths remain NumPy reference simulations. PyTorch differentiates
only through policy outputs, the self-financing trading gains, initial/rebalance/final
costs, and the Rockafellar--Uryasev 95% CVaR objective. The CVaR threshold `eta` is
optimised jointly. Hedge-only loss centres the payoff by its detached batch mean; this
removes a pricing constant without changing policy gradients.

Three nominal policies use the same architecture and budgets but independent path and
initialisation/minibatch seeds. Each uses 2,048 paths, 21 steps, 120 Adam updates,
512-path minibatches, learning rate 0.002, and 5-bp proportional costs. A separate
128-path, 200-update diagnostic must demonstrate small-batch overfitting.

## Frozen validation

Unit tests require the hand-calculated CVaR value and loss orientation, non-zero finite
network gradients, a positive derivative of loss with respect to transaction cost,
position bounds, exact zero position after knock-out, and exact checkpoint restoration.

The seeded phase passes only if:

- all training, model, diagnostic, and evaluation seeds are disjoint;
- each policy's full-training-batch objective falls below 90% of its initial value;
- the small-batch objective falls below 70% of its initial value;
- nominal evaluation CVaR across the three seeds has coefficient of variation at most
  20%;
- positions remain within the bound and are exactly zero after knock-out;
- all evaluation metrics are finite.

Independent evaluation uses 5,000 common paths in each of the five disclosed Phase 5
environments, seeds 20261020–20261024. The report includes vanilla delta, barrier delta,
and every neural seed at 5 bps. Beating a classical hedge is not a Phase 6 pass
criterion: this phase establishes correct and stable nominal training.

## Frozen results

The first formal command failed the frozen stability and overfit checks because the
full-batch report evaluated the Rockafellar--Uryasev expression at a slowly moving
minibatch-trained `eta`. The correction, recorded in the decision log, evaluates the
mathematical minimum at the full-batch empirical quantile and zero-initialises the
final layer so every seed begins at the same zero-hedge function. No frozen data,
budget, objective, or acceptance threshold changed.

The corrected formal run passed. Initial-to-final full-batch CVaR values were
`11.4775 -> 4.9868`, `11.9028 -> 5.9630`, and `11.8396 -> 5.0242`. The small-batch
diagnostic improved from `9.6296` to `5.6579`. Nominal evaluation CVaR across seeds
was `5.1961 +/- 0.4997`; maximum absolute position was `1.5058`, and the maximum
post-knock-out position was exactly zero. The network has 1,377 trainable parameters.

The table reports classical values and the mean over three neural seeds. All rows use
5-bp costs, 5,000 common evaluation paths, 21 steps, and centred hedge-only loss.

| Environment | Strategy | CVaR95 | P&L SD | Turnover |
|---|---|---:|---:|---:|
| nominal_heston | vanilla_delta | 3.5164 | 2.1634 | 2.3915 |
| nominal_heston | barrier_delta | 8.1045 | 2.5272 | 2.1529 |
| nominal_heston | nominal_neural mean | 5.1961 | 2.4677 | 1.1524 |
| heston_in_range | vanilla_delta | 2.9888 | 3.2370 | 2.3509 |
| heston_in_range | barrier_delta | 6.4004 | 2.0429 | 2.1398 |
| heston_in_range | nominal_neural mean | 5.6151 | 2.8980 | 1.0976 |
| heston_corner | vanilla_delta | 6.4640 | 3.2734 | 2.5817 |
| heston_corner | barrier_delta | 10.3079 | 3.4084 | 2.5221 |
| heston_corner | nominal_neural mean | 7.0355 | 3.2234 | 1.3677 |
| development_bates | vanilla_delta | 9.1149 | 4.3179 | 2.3833 |
| development_bates | barrier_delta | 10.3721 | 3.7127 | 2.2405 |
| development_bates | nominal_neural mean | 6.7108 | 3.4855 | 1.1593 |
| development_regime | vanilla_delta | 5.1206 | 3.0457 | 2.2881 |
| development_regime | barrier_delta | 7.2308 | 2.3853 | 2.0710 |
| development_regime | nominal_neural mean | 5.8830 | 2.7490 | 1.1153 |

The nominal neural hedge does not dominate vanilla delta on nominal CVaR, though it
has lower turnover and lower disclosed Bates CVaR. These are development observations,
not selected performance claims.
