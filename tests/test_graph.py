"""Unit tests for agent.graph LangGraph-compatible stateful workflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.eval_patch import EvalPatchResult
from agent.graph import build_langgraph_workflow, run_agent_graph
from agent.llm import MockLLMProvider


def test_run_agent_graph_resolves_via_repair_loop(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    task = {
        "issue_title": "Fix add function",
        "issue_body": "add(a, b) subtracts instead of adding.",
        "fail_to_pass": ["tests.test_calc::test_add"],
    }

    bad_diff = "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a * b\n"
    good_diff = "--- a/calc.py\n+++ b/calc.py\n@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n"
    llm = MockLLMProvider(
        responses=[f"```diff\n{bad_diff}```", f"```diff\n{good_diff}```"]
    )

    eval_outcomes = [
        EvalPatchResult(applied=True, resolved=False, test_results={"tests.test_calc::test_add": "fail"}),
        EvalPatchResult(applied=True, resolved=True, test_results={"tests.test_calc::test_add": "pass"}),
    ]

    def fake_eval(_task: dict[str, Any], _patch: str, **_kw: Any) -> EvalPatchResult:
        return eval_outcomes.pop(0)

    final_state = run_agent_graph(
        task=task,
        llm=llm,
        repo_dir=tmp_path,
        max_retries=2,
        eval_fn=fake_eval,
    )
    assert final_state["resolved"] is True
    assert final_state["retry_count"] == 1
    assert final_state["history"] == [
        "retrieve_context",
        "solve_issue",
        "validate_and_test",
        "repair_patch",
        "validate_and_test",
    ]
    assert "+    return a + b" in (final_state["patch"] or "")


def test_build_langgraph_workflow_with_stub_state_graph() -> None:
    class _StubStateGraph:
        def __init__(self, _schema: Any) -> None:
            self.nodes: dict[str, Any] = {}
            self.edges: list[tuple[str, str]] = []
            self.cond_edges: list[tuple[str, Any, dict[str, Any]]] = []
            self.entry: str | None = None

        def add_node(self, name: str, fn: Any) -> None:
            self.nodes[name] = fn

        def set_entry_point(self, name: str) -> None:
            self.entry = name

        def add_edge(self, src: str, dst: str) -> None:
            self.edges.append((src, dst))

        def add_conditional_edges(self, src: str, router: Any, mapping: dict[str, Any]) -> None:
            self.cond_edges.append((src, router, mapping))

        def compile(self) -> _StubStateGraph:
            return self

    llm = MockLLMProvider(default_response="```diff\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-1\n+2\n```")
    compiled = build_langgraph_workflow(
        llm=llm,
        state_graph_cls=_StubStateGraph,
        end_node="__END__",
    )
    assert compiled.entry == "retrieve"
    assert set(compiled.nodes.keys()) == {"retrieve", "solve", "validate", "repair"}
    assert ("retrieve", "solve") in compiled.edges
    assert ("solve", "validate") in compiled.edges
    assert ("repair", "validate") in compiled.edges
