"""Unit tests for agent/react_loop.py."""

from pathlib import Path

import pytest

from agent.llm import MockLLMProvider
from agent.react_loop import extract_diff_patch, run_react_agent
from agent.tools import RepoInspector


@pytest.fixture
def sample_sandbox(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "marimo").mkdir()
    (repo / "marimo" / "parser.py").write_text(
        "def parse_cell(cell_id: str):\n    if not cell_id:\n        raise ValueError('Empty cell')\n    return cell_id\n",
        encoding="utf-8",
    )
    return repo


def test_extract_diff_patch_formats() -> None:
    # 1. Fenced diff block
    fenced = """Here is the fix:
```diff
--- a/marimo/parser.py
+++ b/marimo/parser.py
@@ -1,2 +1,3 @@
 def parse_cell(cell_id: str):
+    # handle None
```
Hope this helps!"""
    patch = extract_diff_patch(fenced)
    assert patch is not None
    assert "--- a/marimo/parser.py" in patch
    assert "+    # handle None" in patch

    # 2. Raw diff without fences
    raw = """--- a/file.py\n+++ b/file.py\n@@ -1 +1 @@\n-old\n+new"""
    patch_raw = extract_diff_patch(raw)
    assert patch_raw is not None
    assert "-old" in patch_raw

    # 3. No diff
    assert extract_diff_patch("Just some text with no diff") is None


def test_react_agent_successful_investigation_and_patch(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {
        "pr": 101,
        "issue_title": "Handle None in parse_cell",
        "issue_body": "parse_cell crashes when passed None.",
    }

    turn1 = 'I will search for parse_cell:\n```json\n{"tool": "search_code", "args": {"query": "parse_cell"}}\n```'
    turn2 = 'Reading the file:\n```json\n{"tool": "read_file", "args": {"path": "marimo/parser.py", "start_line": 1, "end_line": 4}}\n```'
    patch_text = (
        "--- a/marimo/parser.py\n"
        "+++ b/marimo/parser.py\n"
        "@@ -1,4 +1,4 @@\n"
        "-def parse_cell(cell_id: str):\n"
        "+def parse_cell(cell_id: str | None):\n"
    )
    turn3 = f"Here is the patch:\n```diff\n{patch_text}\n```"

    llm = MockLLMProvider(responses=[turn1, turn2, turn3])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=5)

    assert result.success is True
    assert result.patch is not None
    assert "--- a/marimo/parser.py" in result.patch
    assert result.turns == 3
    assert result.error is None
    assert result.telemetry.total_prompt_tokens > 0
    assert len(result.conversation) >= 6


def test_react_agent_immediate_patch(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 102, "issue_title": "Quick fix", "issue_body": "Fix it."}

    turn1 = "```diff\n--- a/marimo/parser.py\n+++ b/marimo/parser.py\n@@ -1 +1 @@\n+test\n```"
    llm = MockLLMProvider(responses=[turn1])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=5)
    assert result.success is True
    assert result.turns == 1
    assert result.patch is not None


def test_react_agent_malformed_tool_recovery(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 103, "issue_title": "Bug", "issue_body": "Details"}

    turn1 = "```json\n{malformed json}\n```"
    turn2 = "```diff\n--- a/marimo/parser.py\n+++ b/marimo/parser.py\n@@ -1 +1 @@\n+recovered\n```"
    llm = MockLLMProvider(responses=[turn1, turn2])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=5)
    assert result.success is True
    assert result.turns == 2
    assert "recovered" in str(result.patch)


def test_react_agent_max_turns_exceeded(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 104, "issue_title": "Indecisive agent", "issue_body": "Loop"}

    llm = MockLLMProvider(default_response="Still thinking...")

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=3)
    assert result.success is False
    assert result.patch is None
    assert result.turns == 3
    assert "Exceeded maximum turn budget" in str(result.error)


def test_react_agent_search_replace_recovery_and_conversion(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 105, "issue_title": "Fix None", "issue_body": "Handle None"}

    bad_edit = (
        "```edit marimo/parser.py\n"
        "<<<<<<< SEARCH\n"
        "def nonexistent():\n"
        "=======\n"
        "def fixed():\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    good_edit = (
        "```edit marimo/parser.py\n"
        "<<<<<<< SEARCH\n"
        "def parse_cell(cell_id: str):\n"
        "=======\n"
        "def parse_cell(cell_id: str | None):\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    llm = MockLLMProvider(responses=[bad_edit, good_edit])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=4)
    assert result.success is True
    assert result.turns == 2
    assert result.patch is not None
    assert "--- a/marimo/parser.py" in result.patch
    assert "+def parse_cell(cell_id: str | None):" in result.patch


def test_react_agent_forces_patch_on_final_turn(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 106, "issue_title": "Fix None", "issue_body": "Handle None"}

    tool_call = '```json\n{"tool": "read_file", "args": {"path": "marimo/parser.py", "start_line": 1, "end_line": 4}}\n```'
    forced_edit = (
        "```edit marimo/parser.py\n"
        "<<<<<<< SEARCH\n"
        "def parse_cell(cell_id: str):\n"
        "=======\n"
        "def parse_cell(cell_id: str | None):\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    # Turn 1: tool call, Turn 2 (max_turns): still emits tool call -> forced patch call returns edit
    llm = MockLLMProvider(responses=[tool_call, tool_call, forced_edit])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=2)
    assert result.success is True
    assert result.turns == 2
    assert result.patch is not None
    assert "+def parse_cell(cell_id: str | None):" in result.patch


def test_react_agent_propagates_final_turn_patch_error(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 107, "issue_title": "Fix None", "issue_body": "Handle None"}

    tool_call = '```json\n{"tool": "read_file", "args": {"path": "marimo/parser.py", "start_line": 1, "end_line": 4}}\n```'
    bad_final_edit = (
        "```edit marimo/parser.py\n"
        "<<<<<<< SEARCH\n"
        "nonexistent_line_xyz = 1\n"
        "=======\n"
        "nonexistent_line_xyz = 2\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    llm = MockLLMProvider(responses=[tool_call, bad_final_edit])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=1)
    assert result.success is False
    assert result.patch is None
    assert result.error is not None
    assert "SEARCH block #1 did not match any lines in marimo/parser.py" in result.error


def test_react_agent_rejects_test_file_edits_early(sample_sandbox: Path) -> None:
    (sample_sandbox / "tests").mkdir(exist_ok=True)
    (sample_sandbox / "tests" / "test_parser.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    inspector = RepoInspector(sample_sandbox)
    task = {
        "pr": 108,
        "issue_title": "Fix None",
        "issue_body": "Handle None",
        "test_files": ["tests/test_parser.py"],
    }

    bad_test_edit = (
        "```edit tests/test_parser.py\n"
        "<<<<<<< SEARCH\n"
        "    assert True\n"
        "=======\n"
        "    assert False\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    good_src_edit = (
        "```edit marimo/parser.py\n"
        "<<<<<<< SEARCH\n"
        "def parse_cell(cell_id: str):\n"
        "=======\n"
        "def parse_cell(cell_id: str | None):\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    llm = MockLLMProvider(responses=[bad_test_edit, good_src_edit])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=3)
    assert result.success is True
    assert result.turns == 2
    assert "+def parse_cell(cell_id: str | None):" in (result.patch or "")


def test_react_agent_injects_repo_layout_prefixes(sample_sandbox: Path) -> None:
    inspector = RepoInspector(sample_sandbox)
    task = {"pr": 109, "issue_title": "Fix", "issue_body": "Details"}
    edit = (
        "```edit marimo/parser.py\n"
        "<<<<<<< SEARCH\n"
        "def parse_cell(cell_id: str):\n"
        "=======\n"
        "def parse_cell(cell_id: str | None):\n"
        ">>>>>>> REPLACE\n"
        "```"
    )
    llm = MockLLMProvider(responses=[edit])

    result = run_react_agent(
        task,
        llm=llm,
        inspector=inspector,
        max_turns=2,
        source_prefix="src/flask/",
        test_prefix="tests/",
    )
    assert result.success is True
    sys_msg = llm.history[0][0].content
    assert "src/flask/" in sys_msg
    assert "tests/" in sys_msg
    user_msg = llm.history[0][1].content
    assert "SEARCH/REPLACE" in user_msg


def test_react_agent_retries_once_on_forced_final_turn_patch_error(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    inspector = RepoInspector(repo_root=tmp_path)
    task = {"pr": 202, "issue_title": "Fix x", "issue_body": "Change x to 2"}

    tool_call = '{"tool": "read_file", "args": {"path": "app.py"}}'
    bad_final = "```edit wrong.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```"
    good_retry = "```edit app.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```"
    llm = MockLLMProvider(responses=[tool_call, bad_final, good_retry])

    result = run_react_agent(task, llm=llm, inspector=inspector, max_turns=1)
    assert result.success is True
    assert result.patch is not None
    assert "x = 2" in result.patch
    assert len(llm.history) == 3
    assert "[Patch Error]:" in llm.history[2][-1].content


def test_extract_candidate_patch_rejects_indentation_error_early(tmp_path: Path) -> None:
    from agent.react_loop import extract_candidate_patch

    (tmp_path / "console.py").write_text("def run():\n    if True:\n        pass\n", encoding="utf-8")
    bad_edit = (
        "```edit console.py\n"
        "<<<<<<< SEARCH\n"
        "    if True:\n"
        "        pass\n"
        "=======\n"
        "    if True:\n"
        "    pass\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    patch, err = extract_candidate_patch(bad_edit, repo_dir=tmp_path)
    assert patch is None
    assert err is not None
    assert "IndentationError" in err
