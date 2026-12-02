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


def test_raw_diff_trims_trailing_prose(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    raw_llm = (
        "Sure! Here is the raw unified diff:\n\n"
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet():\n"
        "-    return 'hello'\n"
        "+    return 'fixed'\n"
        "\n"
        "Hope this resolves the issue! Let me know if you need anything else.\n"
    )
    normalized = normalize_diff(raw_llm)
    assert "Hope this resolves" not in normalized
    res = apply_patch(tmp_path, raw_llm)
    assert res.success
    assert res.applied_via == "git_apply"
    assert "return 'fixed'" in (tmp_path / "app.py").read_text(encoding="utf-8")

    # Multi-file raw diff with '\ No newline at end of file' after completed hunk
    (tmp_path / "second.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "second.py"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "add second"], cwd=tmp_path, check=True, capture_output=True)
    raw_multi = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def greet():\n"
        "-    return 'fixed'\n"
        "+    return 'done'\n"
        "\\ No newline at end of file\n"
        "--- a/second.py\n"
        "+++ b/second.py\n"
        "@@ -1 +1 @@\n"
        "-x = 1\n"
        "+x = 2\n"
        "\nExplanation after multi-file diff.\n"
    )
    trimmed_multi = normalize_diff(raw_multi)
    assert "\\ No newline at end of file" in trimmed_multi
    assert "+++ b/second.py" in trimmed_multi
    assert "Explanation after multi-file diff" not in trimmed_multi


def test_rejects_path_traversal_symlinks_zero_hunks_and_bad_deletions(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_temp_git_repo(repo)
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret\n", encoding="utf-8")

    # Path traversal
    traversal_diff = (
        "--- a/../secret.txt\n"
        "+++ b/../secret.txt\n"
        "@@ -1 +1 @@\n"
        "-top secret\n"
        "+hacked\n"
    )
    res_trav = apply_patch(repo, traversal_diff, check_first=False, fallback_fuzzy=True)
    assert not res_trav.success
    assert "outside repository boundary" in (res_trav.error or "")
    assert outside.read_text(encoding="utf-8") == "top secret\n"

    # Symlink escape
    (repo / "link.txt").symlink_to(outside)
    symlink_diff = (
        "--- a/link.txt\n"
        "+++ b/link.txt\n"
        "@@ -1 +1 @@\n"
        "-top secret\n"
        "+hacked\n"
    )
    res_sym = apply_patch(repo, symlink_diff, check_first=False, fallback_fuzzy=True)
    assert not res_sym.success
    assert "symlink" in (res_sym.error or "").lower()
    assert outside.read_text(encoding="utf-8") == "top secret\n"

    # Zero-hunk malformed header
    zero_hunk_diff = "--- a/app.py\n+++ b/app.py\n"
    res_zero = apply_patch(repo, zero_hunk_diff)
    assert not res_zero.success
    assert "zero hunks" in (res_zero.error or "")

    # Mismatched deletion must NOT delete app.py via fuzzy fallback
    bad_delete = (
        "--- a/app.py\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-unrelated content that does not match\n"
    )
    res_del = apply_patch(repo, bad_delete, check_first=True, fallback_fuzzy=True)
    assert not res_del.success
    assert "does not match existing file" in (res_del.error or "")
    assert (repo / "app.py").exists()

    # Malformed deletion with '+' line (new_length=1) must NOT unlink file via fuzzy fallback
    malformed_delete = (
        "--- a/app.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,1 @@\n"
        "-def greet():\n"
        "-    return 'hello'\n"
        "+unexpected addition\n"
    )
    res_malformed_del = apply_patch(repo, malformed_delete, check_first=True, fallback_fuzzy=True)
    assert not res_malformed_del.success
    assert "non-zero new length" in (res_malformed_del.error or "")
    assert (repo / "app.py").exists()

    # Hard-linked target must be rejected
    hardlink_path = repo / "hardlink.txt"
    hardlink_path.hardlink_to(outside)
    hardlink_diff = (
        "--- a/hardlink.txt\n"
        "+++ b/hardlink.txt\n"
        "@@ -1 +1 @@\n"
        "-top secret\n"
        "+hacked\n"
    )
    res_hard = apply_patch(repo, hardlink_diff, check_first=False, fallback_fuzzy=True)
    assert not res_hard.success
    assert "hard-linked" in (res_hard.error or "")
    assert outside.read_text(encoding="utf-8") == "top secret\n"

    # Zero-length hunk @@ -0,0 +0,0 @@ must be rejected
    zero_len_diff = "--- a/app.py\n+++ /dev/null\n@@ -0,0 +0,0 @@\n"
    res_zero_len = apply_patch(repo, zero_len_diff, check_first=True, fallback_fuzzy=True)
    assert not res_zero_len.success
    assert "zero-length hunk" in (res_zero_len.error or "")
    assert (repo / "app.py").exists()

    # Incomplete hunk (declared 2 old/new lines, only 1 provided before prose) must be rejected
    incomplete_hunk = (
        "--- a/app.py\n"
        "+++ b/app.py\n"
        "@@ -1,2 +1,2 @@\n"
        "-def greet():\n"
        "+def hi():\n"
        "Trailing prose cutting hunk short!\n"
    )
    res_inc = apply_patch(repo, incomplete_hunk, check_first=True, fallback_fuzzy=True)
    assert not res_inc.success
    assert "Malformed hunk" in (res_inc.error or "")
