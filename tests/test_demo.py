import math

import pytest

from robust_hedging.cli import main, run_demo


def test_demo_trains_and_compares_each_strategy_on_both_environments(
    capsys: pytest.CaptureFixture[str],
) -> None:
    options = {"seed": 1, "paths_per_environment": 16, "test_paths": 40, "steps": 3, "updates": 2}
    outcomes = run_demo(**options)
    assert set(outcomes) == {"Heston", "Bates jump stress"}
    for scores in outcomes.values():
        assert set(scores) == {"No hedge", "BS barrier delta", "Nominal neural", "Robust neural"}
        assert all(math.isfinite(score) for score in scores.values())

    args = [
        item
        for name, value in options.items()
        for item in ("--" + name.replace("_", "-"), str(value))
    ]
    main(args)
    captured = capsys.readouterr().out
    assert "95% CVaR of seller losses" in captured
    assert "Bates jump stress" in captured
    assert "Robust neural" in captured
