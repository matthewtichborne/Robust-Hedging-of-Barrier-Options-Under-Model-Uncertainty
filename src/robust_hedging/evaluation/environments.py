"""Disclosed development environments; no confirmation or final-suite content."""

from robust_hedging.models.bates import BatesParameters, simulate_bates
from robust_hedging.models.heston import HestonParameters, HestonPaths
from robust_hedging.models.heston_qe import simulate_heston_qe
from robust_hedging.models.regime_switching import (
    RegimeStateParameters,
    RegimeSwitchingParameters,
    simulate_regime_switching,
)

DEVELOPMENT_ENVIRONMENT_IDS = (
    "nominal_heston",
    "heston_in_range",
    "heston_corner",
    "development_bates",
    "development_regime",
)


def nominal_heston_parameters() -> HestonParameters:
    return HestonParameters(100.0, 0.04, 0.0, 0.0, 2.0, 0.04, 0.5, -0.7, 0.25)


def development_environment_paths(
    environment_id: str, *, n_paths: int, n_steps: int, seed: int
) -> HestonPaths:
    """Simulate one named, disclosed development environment."""
    if environment_id == "nominal_heston":
        return simulate_heston_qe(
            nominal_heston_parameters(), n_paths=n_paths, n_steps=n_steps, seed=seed
        )
    if environment_id == "heston_in_range":
        heston_parameters = HestonParameters(100.0, 0.0256, 0.0, 0.0, 3.5, 0.0484, 0.35, -0.4, 0.25)
        return simulate_heston_qe(heston_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment_id == "heston_corner":
        heston_parameters = HestonParameters(100.0, 0.09, 0.0, 0.0, 0.6, 0.09, 0.95, -0.88, 0.25)
        return simulate_heston_qe(heston_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
    if environment_id == "development_bates":
        bates_parameters = BatesParameters(nominal_heston_parameters(), 1.0, -0.08, 0.12)
        bates_paths = simulate_bates(bates_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed)
        return HestonPaths(
            times=bates_paths.times, spot=bates_paths.spot, variance=bates_paths.variance
        )
    if environment_id == "development_regime":
        regime_parameters = RegimeSwitchingParameters(
            s0=100.0,
            r=0.0,
            q=0.0,
            maturity=0.25,
            low=RegimeStateParameters(0.0225, 3.0, 0.0225, 0.3, -0.5),
            high=RegimeStateParameters(0.09, 1.5, 0.09, 0.8, -0.8),
            transition_matrix=((0.98, 0.02), (0.05, 0.95)),
            initial_high_probability=0.2,
        )
        regime_paths = simulate_regime_switching(
            regime_parameters, n_paths=n_paths, n_steps=n_steps, seed=seed
        )
        return HestonPaths(
            times=regime_paths.times,
            spot=regime_paths.spot,
            variance=regime_paths.variance,
        )
    raise ValueError(f"unknown disclosed environment: {environment_id}")
