"""MCP server exposing sandboxed repo inspection, BM25 search, and patch check tools.

Supports both direct in-process JSON-RPC tool dispatch via `MCPToolRegistry` (hermetic,
zero-dependency) and live stdio/SSE transport via the official `mcp` SDK (`FastMCP`)
when installed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent.patch import check_patch
from agent.tools import RepoInspector, ToolSecurityError
from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk, chunk_file


@dataclass(frozen=True)
class MCPToolSpec:
    """Metadata and JSON input schema for an exposed MCP tool."""

    name: str
    description: str
    input_schema: dict[str, Any]


class MCPToolRegistry:
    """Sandboxed registry of MCP-compatible repository tools."""

    def __init__(self, repo_root: Path | str = ".") -> None:
        self.repo_root = Path(repo_root).resolve()
        self.inspector = RepoInspector(repo_root=self.repo_root)
        self._bm25: BM25Index | None = None

    def _build_bm25_index(self, max_files: int = 200) -> BM25Index:
        if self._bm25 is not None:
            return self._bm25

        chunks: list[CodeChunk] = []
        count = 0
        for py_file in sorted(self.repo_root.rglob("*.py")):
            if any(part.startswith(".") or part in {"node_modules", "__pycache__"} for part in py_file.parts):
                continue
            rel = str(py_file.relative_to(self.repo_root))
            try:
                content = py_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            chunks.extend(chunk_file(rel, content, strategy="ast"))
            count += 1
            if count >= max_files:
                break

        self._bm25 = BM25Index(chunks)
        return self._bm25

    def list_tools(self) -> list[MCPToolSpec]:
        """Return schemas for all registered MCP tools."""
        return [
            MCPToolSpec(
                name="read_file",
                description="Read lines from a repository file inside the sandboxed root.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            ),
            MCPToolSpec(
                name="search_code",
                description="Search repository source files for keywords or regex patterns.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "path_prefix": {"type": "string"},
                        "is_regex": {"type": "boolean"},
                        "max_results": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            MCPToolSpec(
                name="list_dir",
                description="List directory tree inside the sandboxed repository root.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "max_depth": {"type": "integer"},
                    },
                },
            ),
            MCPToolSpec(
                name="search_bm25",
                description="Rank repository Python chunks using BM25 keyword retrieval.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "top_k": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            MCPToolSpec(
                name="check_patch",
                description="Validate a unified git diff patch via git apply --check.",
                input_schema={
                    "type": "object",
                    "properties": {"diff_text": {"type": "string"}},
                    "required": ["diff_text"],
                },
            ),
        ]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a named tool with JSON arguments and return a structured result dict."""
        args = arguments or {}
        try:
            if name == "read_file":
                file_content = self.inspector.read_file(
                    path=str(args["path"]),
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                )
                return {"ok": True, "content": file_content}

            if name == "search_code":
                search_hits = self.inspector.search_code(
                    query=str(args["query"]),
                    path_prefix=str(args.get("path_prefix", "")),
                    is_regex=bool(args.get("is_regex", False)),
                    max_results=int(args.get("max_results", 50)),
                )
                return {"ok": True, "content": search_hits}

            if name == "list_dir":
                dir_entries = self.inspector.list_dir(
                    path=str(args.get("path", "")),
                    max_depth=int(args.get("max_depth", 2)),
                )
                return {"ok": True, "content": dir_entries}

            if name == "search_bm25":
                index = self._build_bm25_index()
                hits = index.search_chunks(
                    query=str(args["query"]),
                    top_k=int(args.get("top_k", 10)),
                )
                return {
                    "ok": True,
                    "results": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "path": chunk.path,
                            "start_line": chunk.start_line,
                            "end_line": chunk.end_line,
                            "score": round(score, 4),
                            "content": chunk.content,
                        }
                        for chunk, score in hits
                    ],
                }

            if name == "check_patch":
                res = check_patch(self.repo_root, str(args["diff_text"]))
                return {"ok": res.success, **asdict(res)}

            return {"ok": False, "error": f"Unknown MCP tool: {name}"}

        except (ToolSecurityError, FileNotFoundError, KeyError, ValueError, TypeError) as exc:
            return {"ok": False, "error": str(exc)}


def create_fastmcp_server(
    repo_root: Path | str = ".",
    server_name: str = "repo-issue-agent",
    fastmcp_cls: Callable[..., Any] | None = None,
) -> Any:
    """Create and configure an official MCP FastMCP server wrapping MCPToolRegistry."""
    if fastmcp_cls is None:
        try:
            from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

            fastmcp_cls = MCPServer
        except ImportError:
            try:
                from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

                fastmcp_cls = FastMCP
            except ImportError as exc:
                raise ImportError(
                    "The official `mcp` package is required to run the MCP stdio server. "
                    "Install it with `pip install mcp`."
                ) from exc

    registry = MCPToolRegistry(repo_root=repo_root)
    mcp = fastmcp_cls(server_name)

    @mcp.tool()
    def read_file(path: str, start_line: int | None = None, end_line: int | None = None) -> str:
        """Read lines from a repository file."""
        return json.dumps(registry.call_tool("read_file", {"path": path, "start_line": start_line, "end_line": end_line}))

    @mcp.tool()
    def search_code(query: str, path_prefix: str = "", is_regex: bool = False, max_results: int = 50) -> str:
        """Search repository files for text or regex."""
        return json.dumps(registry.call_tool("search_code", {"query": query, "path_prefix": path_prefix, "is_regex": is_regex, "max_results": max_results}))

    @mcp.tool()
    def list_dir(path: str = "", max_depth: int = 2) -> str:
        """List directory contents."""
        return json.dumps(registry.call_tool("list_dir", {"path": path, "max_depth": max_depth}))

    @mcp.tool()
    def search_bm25(query: str, top_k: int = 10) -> str:
        """Search Python repository chunks using BM25."""
        return json.dumps(registry.call_tool("search_bm25", {"query": query, "top_k": top_k}))

    @mcp.tool()
    def validate_patch(diff_text: str) -> str:
        """Validate a unified git diff patch."""
        return json.dumps(registry.call_tool("check_patch", {"diff_text": diff_text}))

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repo-issue-agent MCP stdio server.")
    parser.add_argument("--repo-dir", default=".", help="Target repository root")
    args = parser.parse_args()
    server = create_fastmcp_server(repo_root=args.repo_dir)
    server.run()


if __name__ == "__main__":
    main()
