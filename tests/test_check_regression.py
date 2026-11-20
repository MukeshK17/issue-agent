"""Offline unit tests for evals/check_regression.py."""

import json
from pathlib import Path

import pytest

from evals.check_regression import (
    DEFAULT_BASELINE,
    check_regression,
    extract_summary,
    format_comparison_table,
    main,
)


def test_extract_summary_valid() -> None:
    data = {
        "summary": {
            "Recall@1": 0.1,
            "Recall@5": 0.35,
            "Recall@10": 0.5,
            "MRR": 0.3,
        }
    }
    extracted = extract_summary(data)
    assert extracted["Recall@1"] == 0.1
    assert extracted["MRR"] == 0.3

    # Test lowercase keys
    data_lower = {
        "recall@1": "0.1",
        "recall@5": "0.35",
        "recall@10": "0.5",
        "mrr": "0.3",
    }
    extracted_lower = extract_summary(data_lower)
    assert extracted_lower["Recall@10"] == 0.5


def test_extract_summary_missing_key() -> None:
    with pytest.raises(ValueError, match="Missing required metric"):
        extract_summary({"summary": {"Recall@1": 0.1}})


def test_check_regression_pass() -> None:
    current = {
        "Recall@1": 0.08,
        "Recall@5": 0.33,
        "Recall@10": 0.46,
        "MRR": 0.26,
    }
    passed, alerts = check_regression(current, DEFAULT_BASELINE, tolerance=0.02)
    assert passed is True
    assert len(alerts) == 0


def test_check_regression_within_tolerance() -> None:
    # Dropped by 0.01 (within 0.02 tolerance)
    current = {
        "Recall@1": 0.065,
        "Recall@5": 0.320,
        "Recall@10": 0.445,
        "MRR": 0.250,
    }
    passed, alerts = check_regression(current, DEFAULT_BASELINE, tolerance=0.02)
    assert passed is True
    assert len(alerts) == 0


def test_check_regression_fail() -> None:
    # Dropped significantly
    current = {
        "Recall@1": 0.02,
        "Recall@5": 0.15,
        "Recall@10": 0.20,
        "MRR": 0.10,
    }
    passed, alerts = check_regression(current, DEFAULT_BASELINE, tolerance=0.02)
    assert passed is False
    assert len(alerts) == 4
    assert any("Recall@10" in a for a in alerts)


def test_check_regression_invalid_tolerance() -> None:
    current = {"Recall@1": 0.1, "Recall@5": 0.2, "Recall@10": 0.3, "MRR": 0.4}
    with pytest.raises(ValueError, match="Tolerance must be non-negative"):
        check_regression(current, current, tolerance=-0.01)


def test_format_comparison_table() -> None:
    current = {
        "Recall@1": 0.1,
        "Recall@5": 0.35,
        "Recall@10": 0.45,
        "MRR": 0.25,
    }
    table = format_comparison_table(current, DEFAULT_BASELINE, tolerance=0.02)
    assert "RETRIEVAL REGRESSION AUDIT REPORT" in table
    assert "Recall@10" in table
    assert "ACCEPTABLE" in table or "IMPROVED" in table


def test_main_cli_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    current_file = tmp_path / "current.json"
    current_file.write_text(
        json.dumps({"summary": DEFAULT_BASELINE}),
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.argv", ["check_regression.py", "--current", str(current_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 0


def test_main_cli_regression_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bad_metrics = {
        "summary": {
            "Recall@1": 0.01,
            "Recall@5": 0.05,
            "Recall@10": 0.08,
            "MRR": 0.05,
        }
    }
    current_file = tmp_path / "current_bad.json"
    current_file.write_text(json.dumps(bad_metrics), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["check_regression.py", "--current", str(current_file)])

    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1


def test_main_cli_missing_current_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing = tmp_path / "missing.json"
    monkeypatch.setattr("sys.argv", ["check_regression.py", "--current", str(missing)])
    with pytest.raises(SystemExit) as exc_info:
        main()
    assert exc_info.value.code == 1
