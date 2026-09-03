import json
from pathlib import Path

import pytest

from robust_hedging.reporting.report import _validate_frozen_inputs, build_report


def test_report_build_is_deterministic_and_contains_all_core_tables() -> None:
    root = Path(__file__).resolve().parents[2]
    first = build_report(root, compile_pdf=False)
    first_tables = (root / first["tables"]).read_bytes()
    first_results = (root / first["result_tables"]).read_bytes()

    second = build_report(root, compile_pdf=False)

    assert (root / second["tables"]).read_bytes() == first_tables
    assert (root / second["result_tables"]).read_bytes() == first_results
    assert first_results.count(b"\n## ") == 8
    assert b"3 independent seeds" in first_results


def test_report_refuses_changed_frozen_metrics() -> None:
    root = Path(__file__).resolve().parents[2]
    metrics = json.loads((root / "reports/final/metrics.json").read_text())
    headline = json.loads((root / "reports/final/headline.json").read_text())
    metrics.pop()

    with pytest.raises(ValueError, match="3,456"):
        _validate_frozen_inputs(root, metrics, headline)
