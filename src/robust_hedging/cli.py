"""Train and compare two stock-only hedges in a small CPU demonstration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import torch

from robust_hedging.accounting import self_financing_pnl
from robust_hedging.contract import UpAndOutCall, up_and_out_call_payoff
from robust_hedging.environments import sample_heston_environments
from robust_hedging.models import (
    BatesParameters,
    HestonParameters,
    HestonPaths,
    simulate_bates,
    simulate_heston_qe,
)
from robust_hedging.policy import NeuralHedgePolicy, PolicySpecification
from robust_hedging.risk import empirical_cvar
from robust_hedging.training import (
    policy_positions,
    prepare_torch_batch,
    train_policy,
    train_robust_policy,
)

COST_RATE = 0.0005
GROUP_COUNT = 4


def _score(paths: HestonPaths, positions: npt.ArrayLike, contract: UpAndOutCall) -> float:
    payoff = up_and_out_call_payoff(paths.spot, contract)
    result = self_financing_pnl(
        spot=paths.spot,
        times=paths.times,
        target_hedge=positions,
        initial_premium=float(payoff.mean()),
        payoff=payoff,
        rate=0.0,
        cost_rate=COST_RATE,
    )
    return empirical_cvar(result.loss)


def run_demo(
    *,
    seed: int = 42,
    paths_per_environment: int = 256,
    test_paths: int = 2_000,
    steps: int = 21,
    updates: int = 40,
) -> dict[str, dict[str, float]]:
    """Train fresh policies and report paired CVaRs on two fresh test environments."""
    if seed < 0 or min(paths_per_environment, test_paths, steps, updates) <= 0:
        raise ValueError("the seed must be non-negative and demo sizes must be positive")

    contract = UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25)
    heston = HestonParameters(
        s0=100.0,
        v0=0.04,
        r=0.0,
        q=0.0,
        kappa=2.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        maturity=contract.maturity,
    )
    training_environments = sample_heston_environments(n_environments=GROUP_COUNT, seed=seed + 1)
    nominal_paths = simulate_heston_qe(
        heston, n_paths=GROUP_COUNT * paths_per_environment, n_steps=steps, seed=seed + 2
    )
    robust_batches = tuple(
        prepare_torch_batch(
            simulate_heston_qe(
                environment, n_paths=paths_per_environment, n_steps=steps, seed=seed + 3 + i
            ),
            contract,
        )
        for i, environment in enumerate(training_environments)
    )

    # Use the same starting weights, observable inputs and path budget for both policies.
    specification = PolicySpecification(variance_observable=False)
    torch.manual_seed(seed)
    nominal = NeuralHedgePolicy(specification)
    robust = NeuralHedgePolicy(specification)
    robust.load_state_dict(nominal.state_dict())

    group_batch_size = min(paths_per_environment, 64)
    train_policy(
        nominal,
        prepare_torch_batch(nominal_paths, contract),
        cost_rate=COST_RATE,
        updates=updates,
        learning_rate=0.002,
        batch_size=GROUP_COUNT * group_batch_size,
        seed=seed + 10,
    )
    train_robust_policy(
        robust,
        robust_batches,
        cost_rate=COST_RATE,
        updates=updates,
        learning_rate=0.002,
        batch_size_per_environment=group_batch_size,
        seed=seed + 11,
        beta=2.0,
    )

    bates = simulate_bates(
        BatesParameters(heston, jump_intensity=2.0, mean_log_jump=-0.12, jump_volatility=0.18),
        n_paths=test_paths,
        n_steps=steps,
        seed=seed + 101,
    )
    test_environments = {
        "Heston": simulate_heston_qe(heston, n_paths=test_paths, n_steps=steps, seed=seed + 100),
        "Bates jump stress": HestonPaths(bates.times, bates.spot, bates.variance),
    }

    results = {}
    with torch.no_grad():
        for environment, paths in test_environments.items():
            batch = prepare_torch_batch(paths, contract)
            positions = {
                "No hedge": np.zeros_like(paths.spot[:, :-1]),
                "BS barrier delta": np.clip(batch.barrier_delta.numpy(), -2.0, 2.0),
                "Nominal neural": policy_positions(nominal, batch, cost_rate=COST_RATE).numpy(),
                "Robust neural": policy_positions(robust, batch, cost_rate=COST_RATE).numpy(),
            }
            results[environment] = {
                name: _score(paths, hedge, contract) for name, hedge in positions.items()
            }
    return results


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--paths-per-environment", type=int, default=256)
    parser.add_argument("--test-paths", type=int, default=2_000)
    parser.add_argument("--steps", type=int, default=21)
    parser.add_argument("--updates", type=int, default=40)
    args = parser.parse_args(argv)

    try:
        # Small CPU batches benefit from keeping Torch's thread overhead down.
        torch.set_num_threads(1)
        results = run_demo(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))

    print("Demo results | 95% CVaR of seller losses | 5 bp one-way costs")
    print("Fresh training runs. The published experiment is available in the v1.0.0 archive.\n")
    print(f"{'Strategy':<20} {'Heston':>10} {'Bates jump stress':>18}")
    heston = results["Heston"]
    bates = results["Bates jump stress"]
    for strategy, cvar in heston.items():
        print(f"{strategy:<20} {cvar:>10.3f} {bates[strategy]:>18.3f}")


if __name__ == "__main__":
    main()
