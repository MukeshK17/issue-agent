"""End-to-end integration tests for multi-turn autonomous agent execution.

Verifies the complete agent loop: sandboxed inspection, LLM mock turns, tool call parsing,
execution dispatching, context budgeting, token telemetry, syntax verification, and diff application.
"""

from pathlib import Path

from agent.context_budget import CodeSnippet, estimate_tokens, pack_context
from agent.diff_applier import apply_diff
from agent.llm import ChatMessage, MockLLMProvider
from agent.parser import execute_tool_call, parse_tool_calls
from agent.syntax_guard import check_source_syntax
from agent.telemetry import SessionTelemetry
from agent.tools import RepoInspector


def test_agent_multi_turn_repair_lifecycle_e2e(tmp_path: Path) -> None:
    """Simulate a complete 3-turn agent problem-solving lifecycle in a sandboxed repo."""
    # 1. Setup sandboxed target repository
    repo_dir = tmp_path / "sandbox_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    src_dir = repo_dir / "marimo"
    src_dir.mkdir(parents=True, exist_ok=True)

    buggy_code = (
        "class HTTPRouter:\n"
        "    def route(self, path: str) -> str:\n"
        "        # Bug: crashes if path is empty\n"
        "        return path.split('/')[1]\n"
    )
    target_file = src_dir / "server.py"
    target_file.write_text(buggy_code, encoding="utf-8")

    inspector = RepoInspector(repo_dir)
    telemetry = SessionTelemetry(session_id="test-session-e2e")

    # 2. Configure mock model turns
    turn1_response = (
        "I will search for the router class definition.\n"
        "```json\n"
        '{"tool": "search_code", "args": {"query": "class HTTPRouter"}}\n'
        "```"
    )
    turn2_response = (
        "Found the file. Now reading the route method:\n"
        "```json\n"
        '{"tool": "read_file", "args": {"path": "marimo/server.py", "start_line": 1, "end_line": 5}}\n'
        "```"
    )
    diff_patch = (
        "--- a/marimo/server.py\n"
        "+++ b/marimo/server.py\n"
        "@@ -1,4 +1,6 @@\n"
        " class HTTPRouter:\n"
        "     def route(self, path: str) -> str:\n"
        "-        # Bug: crashes if path is empty\n"
        "-        return path.split('/')[1]\n"
        "+        if not path or '/' not in path:\n"
        "+            return 'root'\n"
        "+        return path.split('/')[1]\n"
    )
    turn3_response = f"I have identified the bug and created the patch:\n```diff\n{diff_patch}```"

    llm = MockLLMProvider(
        responses=[turn1_response, turn2_response, turn3_response],
        model="gpt-4o-mini",
    )

    messages = [
        ChatMessage(role="system", content="You are an autonomous issue resolution engineer."),
        ChatMessage(role="user", content="Fix crash in marimo/server.py when route path is empty."),
    ]

    # --- Turn 1: Search ---
    resp1 = llm.complete(messages)
    telemetry.record_turn(
        model=resp1.model,
        prompt_tokens=resp1.prompt_tokens,
        completion_tokens=resp1.completion_tokens,
        latency_ms=50.0,
    )
    parsed1 = parse_tool_calls(resp1.content)
    assert parsed1.has_tool_calls
    tool1 = parsed1.tool_calls[0]
    assert tool1.name == "search_code"
    obs1 = execute_tool_call(tool1, inspector)
    assert "marimo/server.py:1: class HTTPRouter:" in obs1

    messages.append(ChatMessage(role="assistant", content=resp1.content))
    messages.append(ChatMessage(role="user", content=f"Tool observation:\n{obs1}"))

    # --- Turn 2: Inspect code ---
    resp2 = llm.complete(messages)
    telemetry.record_turn(
        model=resp2.model,
        prompt_tokens=resp2.prompt_tokens,
        completion_tokens=resp2.completion_tokens,
        latency_ms=60.0,
    )
    parsed2 = parse_tool_calls(resp2.content)
    assert parsed2.has_tool_calls
    tool2 = parsed2.tool_calls[0]
    assert tool2.name == "read_file"
    obs2 = execute_tool_call(tool2, inspector)
    assert "class HTTPRouter:" in obs2
    assert "def route(self, path: str) -> str:" in obs2

    messages.append(ChatMessage(role="assistant", content=resp2.content))
    messages.append(ChatMessage(role="user", content=f"Tool observation:\n{obs2}"))

    # --- Turn 3: Propose and apply patch ---
    resp3 = llm.complete(messages)
    telemetry.record_turn(
        model=resp3.model,
        prompt_tokens=resp3.prompt_tokens,
        completion_tokens=resp3.completion_tokens,
        latency_ms=80.0,
    )

    # Extract diff
    assert "```diff" in resp3.content
    patch_content = resp3.content.split("```diff")[1].split("```")[0].strip()

    # Pre-validate syntax of target file
    valid_syntax, _ = check_source_syntax(target_file.read_text(encoding="utf-8"))
    assert valid_syntax

    # Apply diff transactionally
    success, err = apply_diff(repo_dir=repo_dir, diff_text=patch_content)
    assert success, f"Patch failed: {err}"

    # Verify updated content and post-patch syntax
    updated_code = target_file.read_text(encoding="utf-8")
    assert "if not path or '/' not in path:" in updated_code
    valid_post_syntax, syntax_err = check_source_syntax(updated_code)
    assert valid_post_syntax, f"Post-patch syntax error: {syntax_err}"

    # Verify telemetry accounting
    assert len(telemetry.turns) == 3
    assert telemetry.total_prompt_tokens > 0
    assert telemetry.total_completion_tokens > 0
    assert telemetry.total_cost_usd > 0.0

    # Context packaging budget test
    snippet = CodeSnippet(path="marimo/server.py", content=updated_code, start_line=1, end_line=6)
    packed = pack_context(
        system_prompt="You are an issue resolution engineer.",
        issue_text="Fix crash in router",
        snippets=[snippet],
        total_budget=4000,
    )
    assert len(packed.included_snippets) == 1
    assert "RELEVANT CODE CONTEXT" in packed.render()
    assert estimate_tokens(updated_code) > 0
