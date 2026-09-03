"""Frozen Phase 9 confirmation environments, isolated from development and final data."""

from robust_hedging.models.bates import BatesParameters, simulate_bates
from robust_hedging.models.heston import HestonParameters, HestonPaths
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.models.regime_switching import (
    RegimeStateParameters,
    RegimeSwitchingParameters,
    simulate_regime_switching,
)

CONFIRMATION_ENVIRONMENT_IDS = (
    "confirmation_heston",
    "confirmation_bates",
    "confirmation_regime",
)


def confirmation_environment_paths(
    environment_id: str, *, n_paths: int, n_steps: int, seed: int
) -> HestonPaths:
    """Simulate one frozen confirmation environment."""
    if environment_id == "confirmation_heston":
        heston_parameters = HestonParameters(
            100.0, 0.0576, 0.0, 0.0, 1.25, 0.0324, 0.65, -0.60, 0.25
        )
        return simulate_heston_qe(heston_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment_id == "confirmation_bates":
        heston = HestonParameters(100.0, 0.0324, 0.0, 0.0, 2.7, 0.0625, 0.55, -0.75, 0.25)
        bates_paths = simulate_bates(
            BatesParameters(heston, 0.6, -0.12, 0.18),
            n_paths=n_paths,
            n_steps=n_steps,
            seed=seed,
        )
        return HestonPaths(
            times=bates_paths.times, spot=bates_paths.spot, variance=bates_paths.variance
        )
    if environment_id == "confirmation_regime":
        regime_parameters = RegimeSwitchingParameters(
            s0=100.0,
            r=0.0,
            q=0.0,
            maturity=0.25,
            low=RegimeStateParameters(0.0256, 3.8, 0.0225, 0.28, -0.45),
            high=RegimeStateParameters(0.1225, 1.1, 0.1024, 0.90, -0.82),
            transition_matrix=((0.955, 0.045), (0.08, 0.92)),
            initial_high_probability=0.30,
        )
        regime_paths = simulate_regime_switching(
            regime_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed
        )
        return HestonPaths(
            times=regime_paths.times,
            spot=regime_paths.spot,
            variance=regime_paths.variance,
        )
    raise ValueError(f"unknown confirmation environment: {environment_id}")
