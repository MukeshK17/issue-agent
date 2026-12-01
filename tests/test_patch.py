"""Unit tests for agent.patch git diff validator and applicator."""

from __future__ import annotations

import subprocess
from pathlib import Path

from agent.patch import (
    apply_patch,
    check_patch,
    extract_modified_files,
    normalize_diff,
)


def _init_temp_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    target = repo_dir / "app.py"
    target.write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)


def test_normalize_and_extract_modified_files() -> None:
    llm_output = (
        "Here is the patch:\n"
        "```diff\n"
        "--- a/src/foo.py\n"
        "+++ b/src/foo.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "--- /dev/null\n"
        "+++ b/src/new.py\n"
        "@@ -0,0 +1 @@\n"
        "+print('new')\n"
        "--- a/src/old.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-obsolete = True\n"
        "```"
    )
    normalized = normalize_diff(llm_output)
    assert normalized.endswith("\n")
    assert "```" not in normalized
    files = extract_modified_files(normalized)
    assert files == ["src/foo.py", "src/new.py", "src/old.py"]


def test_check_and_apply_patch_on_git_repo(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    diff = (
        "```diff\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet():\n"
        "-    return 'hello'\n"
        "+    return 'world'\n"
        "```"
    )

    chk = check_patch(tmp_path, diff)
    assert chk.success
    assert chk.applied_via == "check_only"
    assert chk.modified_files == ["app.py"]

    res = apply_patch(tmp_path, diff)
    assert res.success
    assert res.applied_via == "git_apply"
    assert "return 'world'" in (tmp_path / "app.py").read_text(encoding="utf-8")


def test_apply_patch_new_and_deleted_file(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    (tmp_path / "legacy.py").write_text("old = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "legacy.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add legacy"], cwd=tmp_path, check=True, capture_output=True)

    diff = (
        "--- /dev/null\n"
        "+++ b/added.py\n"
        "@@ -0,0 +1 @@\n"
        "+created = True\n"
        "--- a/legacy.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-old = 1\n"
    )
    res = apply_patch(tmp_path, diff)
    assert res.success
    assert (tmp_path / "added.py").read_text(encoding="utf-8") == "created = True\n"
    assert not (tmp_path / "legacy.py").exists()


def test_apply_patch_fuzzy_fallback_and_errors(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    # Shift lines in file so exact git apply check rejects at line 1
    (tmp_path / "app.py").write_text("# comment\n# extra\ndef greet():\n    return 'hello'\n", encoding="utf-8")
    drifted_diff = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet():\n"
        "-    return 'hello'\n"
        "+    return 'hi'\n"
    )

    chk = check_patch(tmp_path, drifted_diff)
    assert not chk.success

    res_fuzzy = apply_patch(tmp_path, drifted_diff, check_first=True, fallback_fuzzy=True)
    assert res_fuzzy.success
    assert res_fuzzy.applied_via == "fuzzy_applier"
    assert "return 'hi'" in (tmp_path / "app.py").read_text(encoding="utf-8")

    # Missing repo directory & missing headers edge cases
    assert not check_patch(tmp_path / "missing", drifted_diff).success
    assert not check_patch(tmp_path, "just plain text").success
    assert not apply_patch(tmp_path, "").success
