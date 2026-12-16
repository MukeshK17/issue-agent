"""Offline unit tests for agent/diff_applier.py."""

from __future__ import annotations

from pathlib import Path

from agent.diff_applier import (
    apply_diff,
    parse_search_replace_blocks,
    parse_unified_diff,
    search_replace_to_unified_diff,
)


def test_parse_unified_diff_basic() -> None:
    diff_text = """--- a/src/math.py
+++ b/src/math.py
@@ -1,3 +1,3 @@
 def add(a, b):
-    return a - b
+    return a + b
"""
    patches = parse_unified_diff(diff_text)
    assert len(patches) == 1
    p = patches[0]
    assert p.old_path == "src/math.py"
    assert p.new_path == "src/math.py"
    assert len(p.hunks) == 1
    h = p.hunks[0]
    assert h.old_start == 1
    assert h.new_start == 1
    assert len(h.lines) == 3


def test_apply_diff_exact_single_file(tmp_path: Path) -> None:
    file = tmp_path / "calc.py"
    file.write_text("def mul(a, b):\n    return a * b\n", encoding="utf-8")

    diff = """--- a/calc.py
+++ b/calc.py
@@ -1,2 +1,3 @@
 def mul(a, b):
+    # Multiply numbers
     return a * b
"""
    success, err = apply_diff(tmp_path, diff)
    assert success is True
    assert err is None
    assert file.read_text(encoding="utf-8") == "def mul(a, b):\n    # Multiply numbers\n    return a * b\n"


def test_apply_diff_multiple_hunks_with_offset(tmp_path: Path) -> None:
    file = tmp_path / "module.py"
    original = "line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8\n"
    file.write_text(original, encoding="utf-8")

    diff = """--- a/module.py
+++ b/module.py
@@ -2,2 +2,3 @@
 line2
+inserted_after_2
 line3
@@ -6,2 +7,2 @@
 line6
-line7
+line7_modified
"""
    success, err = apply_diff(tmp_path, diff)
    assert success is True
    assert err is None
    updated = file.read_text(encoding="utf-8")
    assert "inserted_after_2" in updated
    assert "line7_modified" in updated


def test_apply_diff_fuzzy_fallback(tmp_path: Path) -> None:
    file = tmp_path / "fuzzy.py"
    # Target lines are shifted down by 3 lines compared to hunk nominal start 10
    file.write_text("pre1\npre2\npre3\ntarget_a\ntarget_b\npost\n", encoding="utf-8")

    # Diff claims targets start at line 1, but they are at line 4 (nominal mismatch of 3)
    diff = """--- a/fuzzy.py
+++ b/fuzzy.py
@@ -1,2 +1,2 @@
 target_a
-target_b
+target_b_fixed
"""
    # Exact matching without fuzzy should fail
    success_exact, err_exact = apply_diff(tmp_path, diff, allow_fuzzy=False)
    assert success_exact is False
    assert err_exact is not None

    # Fuzzy matching within window should find line 4 and succeed
    success_fuzzy, err_fuzzy = apply_diff(tmp_path, diff, allow_fuzzy=True, fuzzy_window=5)
    assert success_fuzzy is True
    assert err_fuzzy is None
    assert "target_b_fixed" in file.read_text(encoding="utf-8")


def test_apply_diff_creates_new_file(tmp_path: Path) -> None:
    diff = """--- /dev/null
+++ b/nested/new_file.py
@@ -0,0 +1,2 @@
+def greet():
+    return "hello"
"""
    success, err = apply_diff(tmp_path, diff)
    assert success is True
    assert err is None
    new_f = tmp_path / "nested" / "new_file.py"
    assert new_f.exists()
    assert "def greet():" in new_f.read_text(encoding="utf-8")


def test_apply_diff_deletes_file(tmp_path: Path) -> None:
    f = tmp_path / "to_delete.txt"
    f.write_text("goodbye\n", encoding="utf-8")

    diff = """--- a/to_delete.txt
+++ /dev/null
@@ -1,1 +0,0 @@
-goodbye
"""
    success, err = apply_diff(tmp_path, diff)
    assert success is True
    assert err is None
    assert not f.exists()


def test_apply_diff_atomic_rollback_on_failure(tmp_path: Path) -> None:
    f1 = tmp_path / "file1.py"
    f2 = tmp_path / "file2.py"
    f1.write_text("original_1\n", encoding="utf-8")
    f2.write_text("original_2\n", encoding="utf-8")

    # Hunk for file1 matches, but hunk for file2 specifies nonexistent text
    diff = """--- a/file1.py
+++ b/file1.py
@@ -1,1 +1,1 @@
-original_1
+modified_1
--- a/file2.py
+++ b/file2.py
@@ -1,1 +1,1 @@
-nonexistent_text
+broken
"""
    success, err = apply_diff(tmp_path, diff)
    assert success is False
    assert err is not None
    # Verify file1 was rolled back and NOT modified
    assert f1.read_text(encoding="utf-8") == "original_1\n"
    assert f2.read_text(encoding="utf-8") == "original_2\n"


def test_apply_diff_empty_string(tmp_path: Path) -> None:
    success, err = apply_diff(tmp_path, "")
    assert success is True
    assert err is None


def test_apply_diff_full_file_search_and_trailing_ws_fallback(tmp_path: Path) -> None:
    f = tmp_path / "shifted.py"
    prefix = "\n".join(f"# pad {i}" for i in range(25))
    f.write_text(f"{prefix}\ndef target():   \n    return 1\n", encoding="utf-8")

    # Hunk claims line 1, but target is at line 26 (> default fuzzy_window=5) with trailing spaces
    diff = """--- a/shifted.py
+++ b/shifted.py
@@ -1,2 +1,2 @@
 def target():
-    return 1
+    return 2
"""
    success, err = apply_diff(tmp_path, diff, allow_fuzzy=True, fuzzy_window=5)
    assert success is True
    assert err is None
    assert "return 2" in f.read_text(encoding="utf-8")


def test_parse_and_apply_search_replace_blocks(tmp_path: Path) -> None:
    target = tmp_path / "conduit" / "detector.py"
    target.parent.mkdir(parents=True)
    target.write_text(
        "def detect():\n    # Code keywords\n    keywords = ['python']\n    return keywords\n",
        encoding="utf-8",
    )

    llm_output = """Here is the fix:
```edit conduit/detector.py
<<<<<<< SEARCH
    # Code keywords
    keywords = ['python']
=======
    # Code keywords (expanded)
    keywords = ['python', 'rust', 'go']
>>>>>>> REPLACE
```
"""
    edits = parse_search_replace_blocks(llm_output)
    assert len(edits) == 1
    assert edits[0].path == "conduit/detector.py"

    ok, udiff, conv_err = search_replace_to_unified_diff(tmp_path, edits)
    assert ok is True
    assert conv_err is None
    assert udiff is not None
    assert "--- a/conduit/detector.py" in udiff

    applied_ok, apply_err = apply_diff(tmp_path, llm_output)
    assert applied_ok is True
    assert apply_err is None
    updated = target.read_text(encoding="utf-8")
    assert "'rust'" in updated
    assert "# Code keywords (expanded)" in updated


def test_search_replace_mismatch_returns_error(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")

    bad_edit = (
        "```edit mod.py\n"
        "<<<<<<< SEARCH\n"
        "nonexistent = 99\n"
        "=======\n"
        "x = 2\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, bad_edit)
    assert ok is False
    assert "did not match" in (err or "")


def test_search_replace_unique_indent_fallback(tmp_path: Path) -> None:
    target = tmp_path / "indented.py"
    target.write_text("class A:\n    def m(self):\n        x = 1\n        return x\n", encoding="utf-8")

    # Indented with 4 spaces instead of 8 spaces, but unique in file
    edit = (
        "```edit indented.py\n"
        "<<<<<<< SEARCH\n"
        "    x = 1\n"
        "    return x\n"
        "=======\n"
        "        x = 2\n"
        "        return x\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is True
    assert err is None
    assert "x = 2" in target.read_text(encoding="utf-8")


def test_search_replace_strips_line_prefixes_and_handles_blank_lines(tmp_path: Path) -> None:
    target = tmp_path / "router.py"
    target.write_text("def route():\n    a = 1\n\n    b = 2\n    return a + b\n", encoding="utf-8")

    # Copied with `  2 | ` line-number prefixes AND omitted blank line
    edit = (
        "```edit router.py\n"
        "<<<<<<< SEARCH\n"
        "   2 |     a = 1\n"
        "   4 |     b = 2\n"
        "=======\n"
        "   2 |     a = 10\n"
        "   4 |     b = 20\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is True
    assert err is None
    updated = target.read_text(encoding="utf-8")
    assert "a = 10" in updated
    assert "b = 20" in updated
    assert "   2 |" not in updated


def test_search_replace_mismatch_reports_closest_line_hint(tmp_path: Path) -> None:
    target = tmp_path / "signals.py"
    lines = [f"pad_{i} = {i}" for i in range(1, 50)]
    lines[39] = "def collect_signals(items):"
    lines[40] = "    return [x for x in items]"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    edit = (
        "```edit signals.py\n"
        "<<<<<<< SEARCH\n"
        "def collect_signals(items):\n"
        "    return [x + 999 for x in items]\n"
        "=======\n"
        "def collect_signals(items):\n"
        "    return []\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is False
    assert err is not None
    assert "closest match near line" in err


def test_search_replace_missing_file_suggests_repo_paths(tmp_path: Path) -> None:
    real_dir = tmp_path / "pkg" / "ui"
    real_dir.mkdir(parents=True)
    (real_dir / "table.py").write_text("def render():\n    return 1\n", encoding="utf-8")

    edit = (
        "```edit table.py\n"
        "<<<<<<< SEARCH\n"
        "def render():\n"
        "=======\n"
        "def render():\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is False
    assert err is not None
    assert "does not exist in repository" in err
    assert "pkg/ui/table.py" in err


def test_parse_multiple_search_replace_blocks_in_single_fence(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("alpha = 1\nbeta = 2\ngamma = 3\n", encoding="utf-8")

    edit = (
        "```edit app.py\n"
        "<<<<<<< SEARCH\n"
        "alpha = 1\n"
        "=======\n"
        "alpha = 10\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "gamma = 3\n"
        "=======\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is True
    assert err is None
    assert target.read_text(encoding="utf-8") == "alpha = 10\nbeta = 2\n"


def test_parse_colon_fence_and_preceding_path_header(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    a = tmp_path / "pkg" / "a.py"
    b = tmp_path / "pkg" / "b.py"
    a.write_text("x = 1\n", encoding="utf-8")
    b.write_text("y = 2\n", encoding="utf-8")

    edit = (
        "```python:pkg/a.py\n"
        "<<<<<<< SEARCH\n"
        "x = 1\n"
        "=======\n"
        "x = 11\n"
        ">>>>>>> REPLACE\n"
        "```\n\n"
        "### pkg/b.py\n"
        "```\n"
        "<<<<<<< SEARCH\n"
        "y = 2\n"
        "=======\n"
        "y = 22\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is True
    assert err is None
    assert a.read_text(encoding="utf-8") == "x = 11\n"
    assert b.read_text(encoding="utf-8") == "y = 22\n"


def test_search_replace_trims_outer_blank_lines_and_single_line_indent(tmp_path: Path) -> None:
    target = tmp_path / "mod.py"
    target.write_text("def f():\n    return compute_value(1, 2)\n", encoding="utf-8")

    # Wrong indentation on a unique single-line >= 12 chars
    edit_single = (
        "```edit mod.py\n"
        "<<<<<<< SEARCH\n"
        "return compute_value(1, 2)\n"
        "=======\n"
        "    return compute_value(1, 3)\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit_single)
    assert ok is True
    assert err is None
    assert "compute_value(1, 3)" in target.read_text(encoding="utf-8")

    # Outer blank lines in both SEARCH and REPLACE when file has none around the span
    edit_blanks = (
        "```edit mod.py\n"
        "<<<<<<< SEARCH\n"
        "\n"
        "def f():\n"
        "    return compute_value(1, 3)\n"
        "\n"
        "=======\n"
        "\n"
        "def f():\n"
        "    return compute_value(2, 4)\n"
        "\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok2, err2 = apply_diff(tmp_path, edit_blanks)
    assert ok2 is True
    assert err2 is None
    assert target.read_text(encoding="utf-8") == "def f():\n    return compute_value(2, 4)\n"


def test_search_replace_identical_block_names_file(tmp_path: Path) -> None:
    target = tmp_path / "noop.py"
    target.write_text("x = 1\n", encoding="utf-8")

    edit = (
        "```edit noop.py\n"
        "<<<<<<< SEARCH\n"
        "x = 1\n"
        "=======\n"
        "x = 1\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    ok, err = apply_diff(tmp_path, edit)
    assert ok is False
    assert err is not None
    assert "noop.py" in err
    assert "identical" in err
