import numpy as np

from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.hedging.minimum_variance import MinimumVarianceHedge


def test_frozen_ridge_artifact_shape_maps_to_hedge() -> None:
    coefficients = np.zeros((21, 3))
    hedge = MinimumVarianceHedge(
        coefficients, 1e-6, UpAndOutCall(100.0, 120.0, 0.25), 0.0, 0.0, 0.2, 0.04, -2.0, 2.0
    )
    assert hedge.hedge_coefficients.shape == (21, 3)
