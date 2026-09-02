from robust_hedging.derivatives.contracts import UpAndOutCall
from robust_hedging.models.gbm import GBMParameters
from robust_hedging.validation.phase_two import validate_phase_two


def test_phase_two_frozen_smoke_experiment_passes() -> None:
    report = validate_phase_two(
        GBMParameters(s0=100.0, r=0.0, q=0.0, sigma=0.2, maturity=0.25),
        UpAndOutCall(strike=100.0, barrier=120.0, maturity=0.25),
        n_paths=30_000,
        max_steps=252,
        seed=20260902,
    )
    assert report.passed
    prices = [result.price for result in report.monitoring_results]
    knockout_rates = [result.knockout_rate for result in report.monitoring_results]
    assert all(later <= earlier for earlier, later in zip(prices, prices[1:], strict=False))
    assert all(
        later >= earlier for earlier, later in zip(knockout_rates, knockout_rates[1:], strict=False)
    )
    assert report.maximum_post_knockout_abs_hedge == 0.0
    assert report.hedge_results[0].standard_deviation < report.no_hedge_standard_deviation
