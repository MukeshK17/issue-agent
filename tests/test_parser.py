"""Unit tests for agent/parser.py."""

from pathlib import Path

import pytest

from agent.parser import (
    ToolCall,
    ToolParseResult,
    execute_tool_call,
    parse_tool_calls,
    register_tool,
    validate_tool_call,
)
from agent.tools import RepoInspector


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "sample.py").write_text("print('hello world')\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "intro.md").write_text("# Intro\nDocumentation here.\n", encoding="utf-8")
    return repo


def test_validate_tool_call_valid() -> None:
    call, err = validate_tool_call("read_file", {"path": "sample.py", "start_line": "10", "end_line": 20})
    assert err is None
    assert call is not None
    assert call.name == "read_file"
    assert call.args["path"] == "sample.py"
    assert call.args["start_line"] == 10
    assert call.args["end_line"] == 20


def test_validate_tool_call_unknown_tool() -> None:
    call, err = validate_tool_call("delete_file", {"path": "sample.py"})
    assert call is None
    assert err is not None
    assert "Unknown tool 'delete_file'" in err


def test_validate_tool_call_missing_and_unexpected_args() -> None:
    # Missing required 'path'
    call, err = validate_tool_call("read_file", {"start_line": 1})
    assert call is None
    assert err is not None and "missing required argument" in err

    # Unexpected argument
    call2, err2 = validate_tool_call("read_file", {"path": "x.py", "invalid_param": 123})
    assert call2 is None
    assert err2 is not None and "unexpected argument" in err2


def test_parse_json_markdown_block() -> None:
    text = """
    I will inspect the file to locate the bug:
    ```json
    {
        "tool": "read_file",
        "args": {
            "path": "marimo/core.py",
            "start_line": 5,
            "end_line": 15
        }
    }
    ```
    Please check this.
    """
    res: ToolParseResult = parse_tool_calls(text)
    assert res.has_tool_calls
    assert len(res.tool_calls) == 1
    call = res.tool_calls[0]
    assert call.name == "read_file"
    assert call.args["path"] == "marimo/core.py"
    assert call.args["start_line"] == 5


def test_parse_json_list_of_tools() -> None:
    text = """
    ```tool
    [
        {"tool": "list_dir", "args": {"path": "marimo"}},
        {"tool": "search_code", "args": {"query": "def parse"}}
    ]
    ```
    """
    res = parse_tool_calls(text)
    assert len(res.tool_calls) == 2
    assert res.tool_calls[0].name == "list_dir"
    assert res.tool_calls[1].name == "search_code"


def test_parse_xml_tool_call() -> None:
    text = """
    <tool_call name="read_file">
    {"path": "configs/marimo.toml"}
    </tool_call>
    """
    res = parse_tool_calls(text)
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "read_file"
    assert res.tool_calls[0].args["path"] == "configs/marimo.toml"


def test_parse_functional_call_syntax() -> None:
    text = "Action: read_file(path='marimo/ast.py', start_line=12, with_line_numbers=True)"
    res = parse_tool_calls(text)
    assert len(res.tool_calls) == 1
    call = res.tool_calls[0]
    assert call.name == "read_file"
    assert call.args["path"] == "marimo/ast.py"
    assert call.args["start_line"] == 12
    assert call.args["with_line_numbers"] is True


def test_parse_bare_json() -> None:
    text = '{"name": "search_code", "args": {"query": "SyntaxError"}}'
    res = parse_tool_calls(text)
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0].name == "search_code"
    assert res.tool_calls[0].args["query"] == "SyntaxError"


def test_parse_malformed_json_error_handling() -> None:
    text = "```json\n{malformed json, missing quotes}\n```"
    res = parse_tool_calls(text)
    assert len(res.tool_calls) == 0
    assert len(res.errors) > 0
    assert "Malformed JSON" in res.errors[0]


def test_register_custom_tool() -> None:
    register_tool("run_test", required_args={"test_target"}, allowed_args={"timeout"})
    call, err = validate_tool_call("run_test", {"test_target": "tests/test_x.py", "timeout": 30})
    assert err is None
    assert call is not None
    assert call.name == "run_test"
    assert call.args["test_target"] == "tests/test_x.py"


def test_execute_tool_call(sample_repo: Path) -> None:
    inspector = RepoInspector(sample_repo)

    # 1. read_file
    call_read = ToolCall("read_file", {"path": "sample.py", "with_line_numbers": False})
    out_read = execute_tool_call(call_read, inspector)
    assert "print('hello world')" in out_read

    # 2. search_code
    call_search = ToolCall("search_code", {"query": "Documentation"})
    out_search = execute_tool_call(call_search, inspector)
    assert "docs/intro.md:2: Documentation here." in out_search

    # 3. search_code no match
    call_search_none = ToolCall("search_code", {"query": "nonexistent_token_xyz"})
    out_search_none = execute_tool_call(call_search_none, inspector)
    assert "No matching lines found." in out_search_none

    # 4. list_dir
    call_list = ToolCall("list_dir", {"path": ""})
    out_list = execute_tool_call(call_list, inspector)
    assert "[FILE] sample.py" in out_list
    assert "[DIR]  docs" in out_list

    # 5. unknown handler
    call_unknown = ToolCall("custom_unknown", {})
    out_unknown = execute_tool_call(call_unknown, inspector)
    assert "no execution handler" in out_unknown
