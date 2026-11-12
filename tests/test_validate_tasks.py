"""Unit tests for dataset/validate_tasks.py."""

from pathlib import Path

from dataset.validate_tasks import validate_record_structure, validate_splits


def test_validate_record_structure_valid() -> None:
    record = {
        "pr": 100,
        "issue": 50,
        "issue_title": "Fix bug",
        "issue_body": "Details here",
        "title_is_fix": True,
        "mentions_fix_location": False,
        "labels": ["bug"],
        "issue_created_at": "2026-11-01T00:00:00Z",
        "pr_title": "Fix bug (#50)",
        "merged_at": "2026-11-02T00:00:00Z",
        "base_sha": "abc1234",
        "merge_commit_sha": "def5678",
        "test_files": ["tests/test_a.py"],
        "source_files": ["marimo/core.py"],
        "fail_to_pass": ["tests/test_a.py::test_fix"],
        "groups": ["test"],
        "verdict": "ok",
    }
    errors = validate_record_structure(record, 0, "dev")
    assert errors == []


def test_validate_record_structure_missing_fields_and_empty_fail_to_pass() -> None:
    record = {
        "pr": 100,
        "fail_to_pass": [],
        "groups": [],
        "verdict": "invalid_verdict",
    }
    errors = validate_record_structure(record, 0, "dev")
    assert any("missing fields" in err for err in errors)
    assert any("fail_to_pass must be a non-empty list" in err for err in errors)
    assert any("groups must be a non-empty list of strings" in err for err in errors)
    assert any("invalid verdict" in err for err in errors)


def test_validate_splits_real_files() -> None:
    # Verifies the committed tasks partitions
    assert validate_splits(Path("tasks")) is True
