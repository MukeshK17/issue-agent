"""Unit tests for agent.eval_patch isolated execution harness."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from agent.eval_patch import evaluate_patch


def test_evaluate_patch_missing_repo_dir(tmp_path: Path) -> None:
    non_existent = tmp_path / "does_not_exist"
    task = {"base_sha": "abc1234", "test_files": ["tests/test_foo.py"]}
    res = evaluate_patch(task, "diff --git a/foo.py b/foo.py", repo_dir=non_existent)
    assert not res.applied
    assert not res.resolved
    assert "directory does not exist" in (res.apply_error or "")


def test_evaluate_patch_missing_base_sha(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {"test_files": ["tests/test_foo.py"]}
    res = evaluate_patch(task, "diff --git a/foo.py b/foo.py", repo_dir=repo_dir)
    assert not res.applied
    assert not res.resolved
    assert "missing 'base_sha'" in (res.apply_error or "")


def test_evaluate_patch_git_checkout_failure(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {"base_sha": "bad_sha", "test_files": ["tests/test_foo.py"]}

    with patch("agent.eval_patch.git", side_effect=RuntimeError("fatal: reference is not a tree")):
        res = evaluate_patch(task, "diff --git a/foo.py b/foo.py", repo_dir=repo_dir)
        assert not res.applied
        assert not res.resolved
        assert "fatal: reference is not a tree" in (res.apply_error or "")


def test_evaluate_patch_empty_patch(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {"base_sha": "abc1234", "test_files": ["tests/test_foo.py"]}

    with patch("agent.eval_patch.git"):
        res = evaluate_patch(task, "   \n", repo_dir=repo_dir)
        assert res.applied
        assert not res.resolved
        assert "empty" in (res.apply_error or "")


def test_evaluate_patch_apply_diff_failure(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {"base_sha": "abc1234", "test_files": ["tests/test_foo.py"]}

    with (
        patch("agent.eval_patch.git"),
        patch("agent.eval_patch.apply_diff", return_value=(False, "Hunk 1 failed")),
    ):
        res = evaluate_patch(task, "some invalid diff", repo_dir=repo_dir)
        assert not res.applied
        assert not res.resolved
        assert "Hunk 1 failed" in (res.apply_error or "")


def test_evaluate_patch_no_test_files(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {"base_sha": "abc1234", "test_files": []}

    with (
        patch("agent.eval_patch.git"),
        patch("agent.eval_patch.apply_diff", return_value=(True, None)),
    ):
        res = evaluate_patch(task, "valid diff", repo_dir=repo_dir)
        assert res.applied
        assert not res.resolved
        assert "No test_files specified" in (res.test_error or "")


def test_evaluate_patch_test_runner_timeout(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {"base_sha": "abc1234", "test_files": ["tests/test_foo.py"]}

    with (
        patch("agent.eval_patch.git"),
        patch("agent.eval_patch.apply_diff", return_value=(True, None)),
        patch("agent.eval_patch.run_tests", return_value=(None, "timeout")),
    ):
        res = evaluate_patch(task, "valid diff", repo_dir=repo_dir)
        assert res.applied
        assert not res.resolved
        assert res.test_error == "timeout"


def test_evaluate_patch_success_and_fail_to_pass(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {
        "base_sha": "abc1234",
        "test_files": ["tests/test_foo.py"],
        "fail_to_pass": ["tests.test_foo::test_bug"],
        "pass_to_pass": ["tests.test_foo::test_existing"],
    }

    mock_results = {
        "tests.test_foo::test_bug": "pass",
        "tests.test_foo::test_existing": "pass",
    }

    with (
        patch("agent.eval_patch.git"),
        patch("agent.eval_patch.apply_diff", return_value=(True, None)),
        patch("agent.eval_patch.run_tests", return_value=(mock_results, None)),
    ):
        res = evaluate_patch(task, "valid diff", repo_dir=repo_dir)
        assert res.applied
        assert res.resolved
        assert res.fail_to_pass_resolved == ["tests.test_foo::test_bug"]
        assert res.pass_to_pass_regressions == []


def test_evaluate_patch_regression_detected(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {
        "base_sha": "abc1234",
        "test_files": ["tests/test_foo.py"],
        "fail_to_pass": ["tests.test_foo::test_bug"],
        "pass_to_pass": ["tests.test_foo::test_existing"],
    }

    mock_results = {
        "tests.test_foo::test_bug": "pass",
        "tests.test_foo::test_existing": "fail",
    }

    with (
        patch("agent.eval_patch.git"),
        patch("agent.eval_patch.apply_diff", return_value=(True, None)),
        patch("agent.eval_patch.run_tests", return_value=(mock_results, None)),
    ):
        res = evaluate_patch(task, "valid diff", repo_dir=repo_dir)
        assert res.applied
        assert not res.resolved
        assert res.pass_to_pass_regressions == ["tests.test_foo::test_existing"]


def test_evaluate_patch_checks_out_test_files_from_merge_commit(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    task = {
        "base_sha": "abc1234",
        "merge_commit_sha": "def5678",
        "test_files": ["tests/test_foo.py"],
        "fail_to_pass": ["tests.test_foo::test_new_feature"],
    }

    with (
        patch("agent.eval_patch.git") as mock_git,
        patch("agent.eval_patch.apply_diff", return_value=(True, None)),
        patch("agent.eval_patch.run_tests", return_value=({"tests.test_foo::test_new_feature": "pass"}, None)),
    ):
        res = evaluate_patch(task, "valid diff", repo_dir=repo_dir)
        assert res.applied
        assert res.resolved
        mock_git.assert_any_call(
            "checkout", "def5678", "--", "tests/test_foo.py", cwd=repo_dir
        )
