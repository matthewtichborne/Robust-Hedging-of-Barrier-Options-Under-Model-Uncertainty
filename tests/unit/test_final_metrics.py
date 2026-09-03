import numpy as np

from robust_hedging.evaluation.final_evaluation import _mean_ci, path_metrics


def test_final_metric_orientation_and_seed_cluster_ci_are_deterministic() -> None:
    spot = np.array([[100.0, 110.0], [100.0, 90.0], [100.0, 100.0]])
    payoff = np.array([10.0, 0.0, 0.0])
    positions = np.zeros((3, 1))
    metrics = path_metrics(
        spot=spot, payoff=payoff, positions=positions, cost_rate=0.0, nominal_premium=2.0
    )
    first = _mean_ci([1.0, 2.0, 3.0], seed=7, resamples=100)
    second = _mean_ci([1.0, 2.0, 3.0], seed=7, resamples=100)

    assert metrics["sample_maximum_loss"] is not None
    assert metrics["sample_maximum_loss"] > 0.0
    assert metrics["total_seller_mean_loss"] is not None
    assert metrics["mean_loss"] is not None
    assert metrics["total_seller_mean_loss"] > metrics["mean_loss"]
    assert first == second
