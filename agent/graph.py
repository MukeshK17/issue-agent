"""LangGraph-compatible stateful workflow orchestrator for issue resolution.

Defines a typed state machine (`AgentGraphState`) connecting context retrieval,
issue solving (zero-shot or ReAct), test evaluation, and conditional repair loops.
Supports both the `langgraph` `StateGraph` runtime (when installed) and a
zero-dependency fallback executor for hermetic offline testing.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, TypedDict

from agent.context_budget import CodeSnippet
from agent.eval_patch import EvalPatchResult, evaluate_patch
from agent.llm import ChatMessage, LLMProvider
from agent.react_loop import extract_candidate_patch, run_react_agent
from agent.repair_loop import REPAIR_SYSTEM_PROMPT, format_test_feedback
from agent.tools import RepoInspector
from agent.zero_shot import solve_issue_zero_shot
from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk, chunk_file


class AgentGraphState(TypedDict, total=False):
    """Shared state dictionary passed across workflow graph nodes."""

    task: dict[str, Any]
    repo_dir: str
    snippets: list[CodeSnippet]
    patch: str | None
    eval_result: EvalPatchResult | None
    resolved: bool
    retry_count: int
    max_retries: int
    status: str
    error: str | None
    history: list[str]


def retrieve_context_node(
    state: AgentGraphState,
    top_k: int = 5,
    max_files: int = 100,
) -> dict[str, Any]:
    """Retrieve top-k relevant code snippets using BM25 if not already supplied."""
    history = list(state.get("history", []))
    history.append("retrieve_context")

    existing = state.get("snippets")
    if existing:
        return {"snippets": existing, "history": history, "status": "retrieved"}

    repo_path = Path(state.get("repo_dir", "."))
    if not repo_path.is_dir():
        return {"snippets": [], "history": history, "status": "retrieved"}

    chunks: list[CodeChunk] = []
    count = 0
    for py_file in sorted(repo_path.rglob("*.py")):
        if any(part.startswith(".") or part in {"__pycache__", "node_modules"} for part in py_file.parts):
            continue
        rel = str(py_file.relative_to(repo_path))
        try:
            content = py_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        chunks.extend(chunk_file(rel, content, strategy="ast"))
        count += 1
        if count >= max_files:
            break

    task = state.get("task", {})
    query = f"{task.get('issue_title', '')}\n{task.get('issue_body', '')}".strip()
    if not chunks or not query:
        return {"snippets": [], "history": history, "status": "retrieved"}

    index = BM25Index(chunks)
    hits = index.search_chunks(query, top_k=top_k)
    snippets = [
        CodeSnippet(
            path=c.path,
            content=c.content,
            start_line=c.start_line,
            end_line=c.end_line,
        )
        for c, _ in hits
    ]
    return {"snippets": snippets, "history": history, "status": "retrieved"}


def solve_issue_node(
    state: AgentGraphState,
    llm: LLMProvider,
    use_react: bool = False,
) -> dict[str, Any]:
    """Generate an initial candidate patch via ReAct or zero-shot solver."""
    history = list(state.get("history", []))
    history.append("solve_issue")
    task = state.get("task", {})

    if use_react:
        inspector = RepoInspector(repo_root=Path(state.get("repo_dir", ".")))
        react_res = run_react_agent(task=task, llm=llm, inspector=inspector, max_turns=4)
        return {
            "patch": react_res.patch,
            "error": react_res.error,
            "history": history,
            "status": "solved" if react_res.patch else "no_patch",
        }

    snippets = state.get("snippets", [])
    zero_res = solve_issue_zero_shot(
        task=task,
        code_context=snippets,
        llm=llm,
        repo_dir=state.get("repo_dir", "."),
    )
    return {
        "patch": zero_res.patch,
        "error": zero_res.error,
        "history": history,
        "status": "solved" if zero_res.patch else "no_patch",
    }


def validate_and_test_node(
    state: AgentGraphState,
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
) -> dict[str, Any]:
    """Evaluate candidate patch against repository tests."""
    history = list(state.get("history", []))
    history.append("validate_and_test")

    patch = state.get("patch")
    if not patch or not patch.strip():
        return {
            "resolved": False,
            "eval_result": EvalPatchResult(applied=False, resolved=False, apply_error="Empty patch"),
            "history": history,
            "status": "failed",
        }

    task = state.get("task", {})
    repo_dir = state.get("repo_dir", ".")
    eval_res = eval_fn(task, patch, repo_dir=repo_dir)
    return {
        "eval_result": eval_res,
        "resolved": eval_res.resolved,
        "history": history,
        "status": "resolved" if eval_res.resolved else "needs_repair",
    }


def repair_patch_node(
    state: AgentGraphState,
    llm: LLMProvider,
) -> dict[str, Any]:
    """Refine candidate patch using test failure feedback."""
    history = list(state.get("history", []))
    history.append("repair_patch")

    retry_count = state.get("retry_count", 0) + 1
    current_patch = state.get("patch") or ""
    eval_res = state.get("eval_result") or EvalPatchResult(applied=False, resolved=False)
    task = state.get("task", {})
    issue_desc = task.get("problem_statement", task.get("issue_body", ""))

    feedback = format_test_feedback(eval_res)
    messages = [
        ChatMessage(role="system", content=REPAIR_SYSTEM_PROMPT),
        ChatMessage(
            role="user",
            content=f"Task Description:\n{issue_desc}\n\nCandidate Patch:\n```diff\n{current_patch}\n```\n\n{feedback}",
        ),
    ]
    response = llm.complete(messages, temperature=0.1)
    refined, _ = extract_candidate_patch(
        response.content, repo_dir=state.get("repo_dir", ".")
    )
    refined = refined or current_patch
    return {
        "patch": refined,
        "retry_count": retry_count,
        "history": history,
        "status": "repaired",
    }


def route_after_validation(state: AgentGraphState) -> str:
    """Conditional routing edge deciding whether to terminate or enter repair loop."""
    if state.get("resolved"):
        return "end"
    patch = state.get("patch")
    if not patch or not patch.strip():
        return "end"
    if state.get("retry_count", 0) >= state.get("max_retries", 2):
        return "end"
    return "repair"


def build_langgraph_workflow(
    llm: LLMProvider,
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
    use_react: bool = False,
    state_graph_cls: Any = None,
    end_node: Any = None,
) -> Any:
    """Compile a LangGraph StateGraph wiring retrieval, solving, validation, and repair."""
    if state_graph_cls is None:
        try:
            from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]

            state_graph_cls = StateGraph
            end_node = END
        except ImportError as exc:
            raise ImportError(
                "langgraph is required to compile a StateGraph. Install it with `pip install langgraph`."
            ) from exc

    graph = state_graph_cls(AgentGraphState)
    graph.add_node("retrieve", retrieve_context_node)
    graph.add_node("solve", lambda st: solve_issue_node(st, llm=llm, use_react=use_react))
    graph.add_node("validate", lambda st: validate_and_test_node(st, eval_fn=eval_fn))
    graph.add_node("repair", lambda st: repair_patch_node(st, llm=llm))

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "solve")
    graph.add_edge("solve", "validate")
    graph.add_conditional_edges(
        "validate",
        route_after_validation,
        {"repair": "repair", "end": end_node},
    )
    graph.add_edge("repair", "validate")
    return graph.compile()


def run_agent_graph(
    task: dict[str, Any],
    llm: LLMProvider,
    repo_dir: Path | str = ".",
    snippets: list[CodeSnippet] | None = None,
    max_retries: int = 2,
    use_react: bool = False,
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
) -> AgentGraphState:
    """Execute the stateful issue-solving graph (using LangGraph if installed, else fallback)."""
    state: AgentGraphState = {
        "task": task,
        "repo_dir": str(repo_dir),
        "snippets": list(snippets) if snippets is not None else [],
        "patch": None,
        "eval_result": None,
        "resolved": False,
        "retry_count": 0,
        "max_retries": max_retries,
        "status": "init",
        "error": None,
        "history": [],
    }

    try:
        compiled = build_langgraph_workflow(llm=llm, eval_fn=eval_fn, use_react=use_react)
        result: AgentGraphState = compiled.invoke(state)
        return result
    except ImportError:
        pass

    # Pure-Python state transition fallback when langgraph is not installed
    state.update(retrieve_context_node(state))  # type: ignore[typeddict-item]
    state.update(solve_issue_node(state, llm=llm, use_react=use_react))  # type: ignore[typeddict-item]
    state.update(validate_and_test_node(state, eval_fn=eval_fn))  # type: ignore[typeddict-item]

    while route_after_validation(state) == "repair":
        state.update(repair_patch_node(state, llm=llm))  # type: ignore[typeddict-item]
        state.update(validate_and_test_node(state, eval_fn=eval_fn))  # type: ignore[typeddict-item]

    return state
