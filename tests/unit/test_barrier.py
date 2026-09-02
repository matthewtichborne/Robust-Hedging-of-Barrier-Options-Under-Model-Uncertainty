import numpy as np
import pytest

from robust_hedging.derivatives.barrier import up_and_out_call_payoff
from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.derivatives.monitoring import barrier_alive


def test_barrier_hits_at_initial_intermediate_and_final_dates_without_revival() -> None:
    spot = np.array(
        [
            [100.0, 110.0, 115.0],
            [120.0, 110.0, 115.0],
            [100.0, 120.0, 110.0],
            [100.0, 110.0, 120.0],
            [100.0, 121.0, 119.0],
        ]
    )
    alive = barrier_alive(spot, barrier=120.0)
    np.testing.assert_array_equal(
        alive,
        np.array(
            [
                [True, True, True],
                [False, False, False],
                [True, False, False],
                [True, True, False],
                [True, False, False],
            ]
        ),
    )


def test_up_and_out_payoff_uses_equality_knockout_convention() -> None:
    contract = UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25)
    spot = np.array(
        [
            [100.0, 110.0, 115.0],
            [100.0, 120.0, 115.0],
            [100.0, 110.0, 120.0],
            [100.0, 105.0, 95.0],
        ]
    )
    np.testing.assert_array_equal(up_and_out_call_payoff(spot, contract), [15.0, 0.0, 0.0, 0.0])


def test_contract_requires_barrier_above_strike() -> None:
    with pytest.raises(ValueError, match="barrier > strike"):
        UpAndOutCall(strike=100.0, barrier=100.0, maturity=0.25)
