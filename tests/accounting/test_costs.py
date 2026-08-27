import numpy as np
import pytest

from robust_hedging.hedging.costs import proportional_transaction_cost


def test_proportional_cost_uses_absolute_trade() -> None:
    spot = np.array([100.0, 120.0])
    trade = np.array([0.5, -0.25])
    np.testing.assert_allclose(proportional_transaction_cost(spot, trade, 0.001), [0.05, 0.03])


def test_zero_trade_has_zero_cost() -> None:
    assert proportional_transaction_cost(100.0, 0.0, 0.01) == pytest.approx(0.0)


def test_negative_cost_rate_is_rejected() -> None:
    with pytest.raises(ValueError):
        proportional_transaction_cost(100.0, 1.0, -0.001)
