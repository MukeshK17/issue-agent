"""Hermetic unit tests for mcp_server.server MCP tool registry and FastMCP wrapper."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp_server.server import MCPToolRegistry, create_fastmcp_server


def test_mcp_tool_registry_inspection_and_bm25(tmp_path: Path) -> None:
    src = tmp_path / "app.py"
    src.write_text("def compute_sum(a, b):\n    return a + b\n", encoding="utf-8")

    registry = MCPToolRegistry(repo_root=tmp_path)
    tool_names = [t.name for t in registry.list_tools()]
    assert {"read_file", "search_code", "list_dir", "search_bm25", "check_patch"} <= set(tool_names)

    read_res = registry.call_tool("read_file", {"path": "app.py", "start_line": 1, "end_line": 2})
    assert read_res["ok"]
    assert "compute_sum" in read_res["content"]

    search_res = registry.call_tool("search_code", {"query": "compute_sum"})
    assert search_res["ok"]
    assert search_res["content"][0]["path"] == "app.py"

    list_res = registry.call_tool("list_dir", {"path": "", "max_depth": 1})
    assert list_res["ok"]
    assert any("app.py" in str(item) for item in list_res["content"])

    bm25_res = registry.call_tool("search_bm25", {"query": "compute_sum", "top_k": 3})
    assert bm25_res["ok"]
    assert len(bm25_res["results"]) == 1
    assert bm25_res["results"][0]["path"] == "app.py"

    # Security sandbox check
    sec_res = registry.call_tool("read_file", {"path": "../secret.txt"})
    assert not sec_res["ok"]
    assert "Access denied" in sec_res["error"]

    unknown_res = registry.call_tool("nonexistent_tool", {})
    assert not unknown_res["ok"]


def test_create_fastmcp_server_with_stub() -> None:
    class _StubFastMCP:
        def __init__(self, name: str) -> None:
            self.name = name
            self.registered: dict[str, Callable[..., Any]] = {}

        def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.registered[fn.__name__] = fn
                return fn

            return decorator

    server = create_fastmcp_server(repo_root=".", server_name="test-mcp", fastmcp_cls=_StubFastMCP)
    assert server.name == "test-mcp"
    assert {"read_file", "search_code", "list_dir", "search_bm25", "validate_patch"} == set(
        server.registered.keys()
    )
    payload = json.loads(server.registered["list_dir"]("", 1))
    assert payload["ok"] is True
