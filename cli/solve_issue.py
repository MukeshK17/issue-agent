"""End-to-end live issue resolution CLI runner.

Unites live GitHub issue ingestion, BM25 code retrieval, autonomous solving
(`zero_shot`, `react`, or `repair`), safety path & budget guardrails, and
automated draft Pull Request submission.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.context_budget import CodeSnippet
from agent.diff_applier import apply_hunks_to_lines, parse_unified_diff
from agent.eval_patch import EvalPatchResult, evaluate_patch
from agent.git_pr import GitPRResult, submit_patch_pr
from agent.live_issue import fetch_live_issue
from agent.llm import LLMProvider, create_llm_provider
from agent.react_loop import run_react_agent
from agent.repair_loop import run_repair_loop
from agent.safety import (
    BudgetExceededError,
    SafetyPolicy,
    SpendBudgetGuard,
    validate_diff_safety,
)
from agent.tools import RepoInspector
from agent.zero_shot import solve_issue_zero_shot
from retrieval.bm25 import BM25Index
from retrieval.chunking import CodeChunk, chunk_file


@dataclass
class LiveSolveOutcome:
    """Complete result of an end-to-end live issue resolution run."""

    success: bool
    issue_id: str
    strategy: str
    patch: str | None = None
    pr_result: GitPRResult | None = None
    cost_usd: float = 0.0
    total_tokens: int = 0
    error: str | None = None


def _retrieve_snippets(
    repo_dir: Path,
    query: str,
    top_k: int = 6,
    max_files: int = 150,
) -> list[CodeSnippet]:
    if not repo_dir.is_dir() or not query.strip():
        return []

    chunks: list[CodeChunk] = []
    count = 0
    for py_file in sorted(repo_dir.rglob("*.py")):
        if any(part.startswith(".") or part in {"__pycache__", "node_modules"} for part in py_file.parts):
            continue
        rel = str(py_file.relative_to(repo_dir))
        try:
            content = py_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        chunks.extend(chunk_file(rel, content, strategy="ast"))
        count += 1
        if count >= max_files:
            break

    if not chunks:
        return []

    hits = BM25Index(chunks).search_chunks(query, top_k=top_k)
    return [
        CodeSnippet(path=c.path, content=c.content, start_line=c.start_line, end_line=c.end_line)
        for c, _ in hits
    ]


def solve_live_issue(
    issue_spec: str,
    repo_dir: Path | str = ".",
    strategy: str = "react",
    max_cost_usd: float = 0.50,
    dry_run: bool = True,
    draft: bool = True,
    base_branch: str = "main",
    test_files: list[str] | None = None,
    llm: LLMProvider | None = None,
    provider_name: str = "mock",
    model: str | None = None,
    base_url: str | None = None,
    fetch_fn: Callable[..., dict[str, Any]] | None = None,
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
    submit_fn: Callable[..., GitPRResult] = submit_patch_pr,
) -> LiveSolveOutcome:
    """Fetch a live GitHub issue, solve it safely, and optionally open a draft PR."""
    repo_path = Path(repo_dir)
    if strategy not in {"zero_shot", "react", "repair"}:
        raise ValueError(f"Unsupported strategy '{strategy}'. Expected zero_shot, react, or repair.")

    fetcher = fetch_fn or fetch_live_issue
    task = fetcher(issue_spec, test_files=test_files)
    issue_id = str(task.get("id") or issue_spec)

    policy = SafetyPolicy(max_cost_usd=max_cost_usd)
    budget = SpendBudgetGuard(max_cost_usd=max_cost_usd, max_total_tokens=policy.max_total_tokens)
    provider = llm or create_llm_provider(provider=provider_name, model=model, base_url=base_url)

    query = f"{task.get('issue_title', '')}\n{task.get('issue_body', '')}".strip()
    snippets = _retrieve_snippets(repo_path, query)

    patch: str | None = None
    solve_error: str | None = None

    try:
        if strategy == "zero_shot":
            z_res = solve_issue_zero_shot(task=task, code_context=snippets, llm=provider, repo_dir=repo_path)
            budget.record_usage(z_res.prompt_tokens, z_res.completion_tokens, z_res.cost_usd)
            patch = z_res.patch
            solve_error = z_res.error
        elif strategy == "react":
            inspector = RepoInspector(repo_root=repo_path)
            r_res = run_react_agent(task=task, llm=provider, inspector=inspector, max_turns=6)
            budget.record_usage(
                r_res.telemetry.total_prompt_tokens,
                r_res.telemetry.total_completion_tokens,
                r_res.telemetry.total_cost_usd,
            )
            patch = r_res.patch
            solve_error = r_res.error
        else:  # repair
            z_res = solve_issue_zero_shot(task=task, code_context=snippets, llm=provider, repo_dir=repo_path)
            budget.record_usage(z_res.prompt_tokens, z_res.completion_tokens, z_res.cost_usd)
            initial_patch = z_res.patch or ""
            rep_res = run_repair_loop(
                task=task,
                initial_patch=initial_patch,
                llm=provider,
                max_retries=2,
                repo_dir=repo_path,
                eval_fn=eval_fn,
            )
            patch = rep_res.final_patch
            if not rep_res.resolved:
                solve_error = "Repair loop did not resolve all target tests."
    except BudgetExceededError as exc:
        return LiveSolveOutcome(
            success=False,
            issue_id=issue_id,
            strategy=strategy,
            cost_usd=budget.cost_usd,
            total_tokens=budget.total_tokens,
            error=str(exc),
        )

    if not patch or not patch.strip():
        return LiveSolveOutcome(
            success=False,
            issue_id=issue_id,
            strategy=strategy,
            cost_usd=budget.cost_usd,
            total_tokens=budget.total_tokens,
            error=solve_error or "Agent failed to generate a valid patch.",
        )

    safety = validate_diff_safety(patch, policy=policy)
    if not safety.allowed:
        return LiveSolveOutcome(
            success=False,
            issue_id=issue_id,
            strategy=strategy,
            patch=patch,
            cost_usd=budget.cost_usd,
            total_tokens=budget.total_tokens,
            error=safety.reason,
        )

    if dry_run:
        for file_patch in parse_unified_diff(patch):
            target_rel = file_patch.new_path if file_patch.new_path != "/dev/null" else file_patch.old_path
            target_file = repo_path / target_rel
            if target_file.is_file() and file_patch.new_path != "/dev/null":
                orig_lines = target_file.read_text(encoding="utf-8").splitlines()
                applied_ok, _, apply_err = apply_hunks_to_lines(orig_lines, file_patch.hunks)
                if not applied_ok:
                    return LiveSolveOutcome(
                        success=False,
                        issue_id=issue_id,
                        strategy=strategy,
                        patch=patch,
                        cost_usd=budget.cost_usd,
                        total_tokens=budget.total_tokens,
                        error=f"Dry-run patch check failed for {target_rel}: {apply_err}",
                    )

    pr_res = submit_fn(
        repo_dir=repo_path,
        task=task,
        patch_diff=patch,
        base_branch=base_branch,
        draft=draft,
        dry_run=dry_run,
        diagnosis=f"Solved via `{strategy}` strategy.",
        policy=policy,
    )

    return LiveSolveOutcome(
        success=pr_res.success,
        issue_id=issue_id,
        strategy=strategy,
        patch=patch,
        pr_result=pr_res,
        cost_usd=budget.cost_usd,
        total_tokens=budget.total_tokens,
        error=pr_res.error,
    )


def main() -> int:
    """CLI entrypoint for resolving a live GitHub issue."""
    parser = argparse.ArgumentParser(description="Resolve a live GitHub issue autonomously.")
    parser.add_argument("--issue", required=True, help="GitHub issue URL or owner/repo#number")
    parser.add_argument("--repo-dir", default=".", help="Local checkout of target repository")
    parser.add_argument(
        "--strategy",
        default="react",
        choices=["zero_shot", "react", "repair"],
        help="Agent solving strategy",
    )
    parser.add_argument("--max-cost-usd", type=float, default=0.50, help="Hard USD spend cap")
    parser.add_argument("--dry-run", action="store_true", help="Preview patch & PR without pushing")
    parser.add_argument("--no-draft", action="store_true", help="Open ready-for-review PR instead of draft")
    parser.add_argument("--base-branch", default="main", help="Target base branch for PR")
    parser.add_argument("--test-files", nargs="*", default=None, help="Optional test files for repair mode")
    parser.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "ollama", "openai"],
        help="LLM provider backend (use 'ollama' for local models)",
    )
    parser.add_argument("--model", default=None, help="Model name (e.g. qwen2.5-coder:7b or llama3.2)")
    parser.add_argument("--base-url", default=None, help="Override provider base URL (e.g. http://localhost:11434/v1)")
    args = parser.parse_args()

    outcome = solve_live_issue(
        issue_spec=args.issue,
        repo_dir=args.repo_dir,
        strategy=args.strategy,
        max_cost_usd=args.max_cost_usd,
        dry_run=args.dry_run,
        draft=not args.no_draft,
        base_branch=args.base_branch,
        test_files=args.test_files,
        provider_name=args.provider,
        model=args.model,
        base_url=args.base_url,
    )
    if outcome.success:
        print(f"[OK] {outcome.issue_id} ({outcome.strategy}) -> cost=${outcome.cost_usd:.4f}")
        if outcome.pr_result:
            print(f"Branch: {outcome.pr_result.branch} | DryRun: {outcome.pr_result.dry_run}")
            if outcome.pr_result.pr_url:
                print(f"PR: {outcome.pr_result.pr_url}")
        return 0

    print(f"[FAILED] {outcome.issue_id}: {outcome.error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
