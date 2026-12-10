"""Offline unit tests for dataset/verify_tasks.py configuration integration."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from dataset.config import RepoConfig, load_config
from dataset.config import TestRunnerSettings as RunnerSettings
from dataset.verify_tasks import run_tests, verify


def test_run_tests_uses_config_parameters(tmp_path: Path) -> None:
    """Verify that run_tests passes python version, command, and timeout from RepoConfig."""
    base_config = load_config()
    custom_config = RepoConfig(
        repository=base_config.repository,
        paths=base_config.paths,
        filters=base_config.filters,
        test_runner=RunnerSettings(
            command="pytest-custom",
            python_version="3.12",
            timeout=123,
            default_groups=["dev"],
            optional_groups=["extra"],
        ),
    )

    fake_xml_content = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<testsuites><testcase classname="test_mod" name="test_case"/></testsuites>'
    )

    captured_cmds: list[list[str]] = []
    captured_timeouts: list[int] = []

    def mock_sh(cmd: list[str], cwd: Path, timeout: int) -> MagicMock:
        captured_cmds.append(cmd)
        captured_timeouts.append(timeout)
        # Find junitxml argument to write fake output
        for arg in cmd:
            if arg.startswith("--junitxml="):
                xml_path = Path(arg.split("=", 1)[1])
                xml_path.write_text(fake_xml_content, encoding="utf-8")
        proc = MagicMock()
        proc.stdout = "PASSED"
        proc.stderr = ""
        proc.returncode = 0
        return proc

    with patch("dataset.verify_tasks.sh", side_effect=mock_sh):
        results, err = run_tests(
            test_files=["tests/test_sample.py"],
            groups=["--group", "dev"],
            config=custom_config,
            cwd=tmp_path,
        )

    assert err is None
    assert results == {"test_mod::test_case": "pass"}
    assert len(captured_cmds) == 1
    assert captured_timeouts[0] == 123

    cmd = captured_cmds[0]
    # Check that python version and command from config are present
    assert "--python" in cmd
    assert cmd[cmd.index("--python") + 1] == "3.12"
    assert "pytest-custom" in cmd


def test_verify_enforces_safety_against_root_repo() -> None:
    """Ensure verify raises AssertionError if directed at the root repository checkout."""
    task = {"pr": 1, "issue": 1, "merge_commit_sha": "abc", "test_files": ["tests/test_a.py"]}
    with pytest.raises(AssertionError, match="must not run in the root repository"):
        verify(task, groups=[], repo_dir=Path.cwd())


def test_verify_enforces_safety_against_non_git_dir(tmp_path: Path) -> None:
    """Ensure verify raises AssertionError if directed at a directory without .git."""
    task = {"pr": 1, "issue": 1, "merge_commit_sha": "abc", "test_files": ["tests/test_a.py"]}
    with pytest.raises(AssertionError, match="is not a git clone"):
        verify(task, groups=[], repo_dir=tmp_path)


def test_parse_junit_failures_extracts_failure_and_error(tmp_path: Path) -> None:
    """Verify parse_junit_failures captures failure/error messages and tracebacks."""
    from dataset.verify_tasks import parse_junit_failures

    xml_path = tmp_path / "junit.xml"
    xml_path.write_text(
        """<testsuite tests="3">
            <testcase classname="tests.test_a" name="test_ok" />
            <testcase classname="tests.test_a" name="test_assert">
                <failure message="AssertionError: expected 1">Traceback: assert 0 == 1</failure>
            </testcase>
            <testcase classname="" name="tests.test_b">
                <error message="collection error">IndentationError: unexpected indent</error>
            </testcase>
        </testsuite>""",
        encoding="utf-8",
    )

    failures = parse_junit_failures(xml_path)
    assert "tests.test_a::test_assert" in failures
    assert "AssertionError: expected 1" in failures["tests.test_a::test_assert"]
    assert "assert 0 == 1" in failures["tests.test_a::test_assert"]
    assert "::tests.test_b" in failures
    assert "IndentationError: unexpected indent" in failures["::tests.test_b"]


def test_make_memory_limiter_caps_rlimit_data(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _make_memory_limiter returns a callable on POSIX that sets RLIMIT_DATA."""
    import os
    import resource

    from dataset.verify_tasks import _make_memory_limiter

    if os.name != "posix":
        assert _make_memory_limiter() is None
        return

    calls: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _res: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    monkeypatch.setattr(resource, "setrlimit", lambda res, lim: calls.append((res, lim)))

    fn = _make_memory_limiter(max_memory_mb=1024)
    assert fn is not None
    fn()
    assert calls == [(resource.RLIMIT_DATA, (1024 * 1024 * 1024, resource.RLIM_INFINITY))]


def test_run_tests_sync_deps_skips_no_sync_even_when_venv_exists(tmp_path: Path) -> None:
    """Verify sync_deps=True avoids --no-sync even when a local .venv directory exists."""
    (tmp_path / ".venv").mkdir()
    base_config = load_config()
    custom_config = RepoConfig(
        repository=base_config.repository,
        paths=base_config.paths,
        filters=base_config.filters,
        test_runner=RunnerSettings(
            command="pytest",
            python_version="3.12",
            timeout=60,
            default_groups=[],
            optional_groups=[],
            sync_deps=True,
        ),
    )

    captured_cmds: list[list[str]] = []

    def mock_sh(cmd: list[str], cwd: Path, timeout: int) -> MagicMock:
        captured_cmds.append(cmd)
        for arg in cmd:
            if arg.startswith("--junitxml="):
                Path(arg.split("=", 1)[1]).write_text(
                    '<testsuites><testcase classname="m" name="t"/></testsuites>',
                    encoding="utf-8",
                )
        proc = MagicMock()
        proc.stdout = "PASSED"
        proc.stderr = ""
        proc.returncode = 0
        return proc

    with patch("dataset.verify_tasks.sh", side_effect=mock_sh):
        results, err = run_tests(test_files=["tests/test_a.py"], groups=[], config=custom_config, cwd=tmp_path)

    assert err is None
    assert results == {"m::t": "pass"}
    assert "--no-sync" not in captured_cmds[0]
    assert "--python" in captured_cmds[0]


def test_load_and_save_verified_tasks_atomic_and_resilient(tmp_path: Path) -> None:
    """Verify _save_verified_tasks writes atomically and _load_verified_tasks recovers from corrupt files."""
    from dataset.verify_tasks import _load_verified_tasks, _save_verified_tasks

    out = tmp_path / "nested" / "verified_tasks.json"
    out.parent.mkdir(parents=True)
    out.write_text("{corrupt json", encoding="utf-8")
    assert _load_verified_tasks(out) == {}

    records = [{"pr": 101, "verdict": "ok"}, {"pr": 102, "verdict": "partial"}]
    _save_verified_tasks(out, records)
    loaded = _load_verified_tasks(out)
    assert set(loaded.keys()) == {101, 102}
    assert loaded[101]["verdict"] == "ok"
    assert not out.with_suffix(".tmp").exists()


def test_normalize_uv_groups() -> None:
    """Verify bare group names get '--group' while existing flags are preserved."""
    from dataset.verify_tasks import _normalize_uv_groups

    assert _normalize_uv_groups(["test"]) == ["--group", "test"]
    assert _normalize_uv_groups(["--group", "dev"]) == ["--group", "dev"]
    assert _normalize_uv_groups(["--group=test", "extra"]) == ["--group=test", "--group", "extra"]

