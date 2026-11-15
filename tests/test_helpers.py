"""Offline unit tests for dataset helper functions.

Covers issue linking, path classification, test flip detection, and JUnit parsing
with zero network dependencies or external tokens.
"""

from pathlib import Path
from unittest.mock import patch

from dataset.config import PathSettings, RepoConfig, RepositorySettings
from dataset.fetch_prs import fetch_prs, is_python_source, is_python_test, linked_issues
from dataset.verify_tasks import flips, parse_junit


def test_is_python_test() -> None:
    assert is_python_test("tests/test_core.py") is True
    assert is_python_test("tests/nested/test_api.py") is True
    assert is_python_test("tests/conftest.py") is True
    assert is_python_test("marimo/tests/test_core.py") is False
    assert is_python_test("tests/README.md") is False
    assert is_python_test("test_standalone.py") is False


def test_is_python_source() -> None:
    assert is_python_source("marimo/core.py") is True
    assert is_python_source("marimo/server/api.py") is True
    assert is_python_source("tests/test_core.py") is False
    assert is_python_source("marimo/package.json") is False
    assert is_python_source("marimo/styles.css") is False
    assert is_python_source("scratch/inspect.py") is False


def test_linked_issues_real_titles() -> None:
    # Real title pattern with strong link
    pr_strong = {"number": 12000, "title": "Fix bug (fix #11788)", "body": ""}
    strong, weak = linked_issues(pr_strong)
    assert strong == [11788]
    assert weak == []

    # Real title pattern with weak link
    pr_weak = {"number": 12001, "title": "Refactor router (#11562)", "body": ""}
    strong, weak = linked_issues(pr_weak)
    assert strong == []
    assert weak == [11562]


def test_linked_issues_placeholder_filtering() -> None:
    # 123 is a template placeholder and should be excluded from both strong and weak
    pr_placeholder = {
        "number": 12002,
        "title": "fix #123 (#123) and also (#11562)",
        "body": "Resolves #123 and fixes #9999",
    }
    strong, weak = linked_issues(pr_placeholder)
    assert 123 not in strong
    assert 123 not in weak
    assert strong == [9999]
    assert weak == [11562]


def test_linked_issues_custom_placeholders() -> None:
    # Custom placeholder support from RepoConfig
    pr = {
        "number": 12003,
        "title": "fix #456 bug (#789)",
        "body": "Resolves #456",
    }
    strong, weak = linked_issues(pr, placeholders={456})
    assert 456 not in strong
    assert weak == [789]


def test_linked_issues_pr_number_exclusion() -> None:
    # Weak links must exclude the PR's own number
    pr_self = {"number": 11562, "title": "Support feature (#11562)", "body": ""}
    strong, weak = linked_issues(pr_self)
    assert strong == []
    assert weak == []


def test_flips() -> None:
    before = {
        "tests/test_a.py::test_one": "fail",
        "tests/test_a.py::test_two": "pass",
        "tests/test_b.py::test_skipped": "skip",
    }
    after = {
        "tests/test_a.py::test_one": "pass",      # flipped from fail
        "tests/test_a.py::test_two": "pass",      # remained pass (not a flip)
        "tests/test_b.py::test_skipped": "pass",  # flipped from skip
        "tests/test_c.py::test_new": "pass",      # flipped from uncollected/missing
        "tests/test_d.py::test_bad": "fail",      # failed after
    }
    flipped = flips(before, after)
    assert flipped == [
        "tests/test_a.py::test_one",
        "tests/test_b.py::test_skipped",
        "tests/test_c.py::test_new",
    ]


def test_parse_junit(tmp_path: Path) -> None:
    xml_content = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="4" errors="1" failures="1" skipped="1">
    <testcase classname="tests.test_sample" name="test_ok" time="0.01" />
    <testcase classname="tests.test_sample" name="test_fail" time="0.02">
      <failure message="assertion failed">assert False</failure>
    </testcase>
    <testcase classname="tests.test_sample" name="test_skip" time="0.00">
      <skipped message="ignored">skip reason</skipped>
    </testcase>
    <testcase classname="tests.test_sample" name="test_error" time="0.03">
      <error message="runtime error">crash</error>
    </testcase>
  </testsuite>
</testsuites>
"""
    xml_file = tmp_path / "junit.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    parsed = parse_junit(xml_file)
    assert parsed == {
        "tests.test_sample::test_ok": "pass",
        "tests.test_sample::test_fail": "fail",
        "tests.test_sample::test_skip": "skip",
        "tests.test_sample::test_error": "fail",
    }


def test_fetch_prs_compatibility_and_data_dir(tmp_path: Path) -> None:
    custom_config = RepoConfig(
        repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
        paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(tmp_path / "custom_data")),
    )

    with patch("dataset.fetch_prs.paged", return_value=[]):
        # 1. Positional caller compatibility
        recs_pos = fetch_prs("legacy-org", "legacy-repo", data_dir=tmp_path / "legacy")
        assert recs_pos == []
        assert (tmp_path / "legacy" / "pr_records.json").exists()

        # 2. Config positional compatibility
        recs_cfg_pos = fetch_prs(custom_config)
        assert recs_cfg_pos == []
        assert (tmp_path / "custom_data" / "pr_records.json").exists()

        # 3. Config keyword compatibility + default data_dir resolution from config
        custom_data_dir2 = tmp_path / "custom_data2"
        custom_config2 = RepoConfig(
            repository=RepositorySettings(owner="custom-org", repo="custom-repo"),
            paths=PathSettings(source_prefix="src/", test_prefix="tests/", data_dir=str(custom_data_dir2)),
        )
        recs_cfg_kw = fetch_prs(config=custom_config2)
        assert recs_cfg_kw == []
        assert (custom_data_dir2 / "pr_records.json").exists()

        # 4. Legacy call without config or data_dir defaults to DATA
        with patch("dataset.fetch_prs.DATA", tmp_path / "default_data"):
            recs_default = fetch_prs("legacy-org", "legacy-repo")
            assert recs_default == []
            assert (tmp_path / "default_data" / "pr_records.json").exists()

