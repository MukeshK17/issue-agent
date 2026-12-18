"""End-to-end benchmark evaluation runner for autonomous agents on dev split.

Benchmarks single-prompt baseline, multi-turn ReAct loops, and iterative repair
across tasks/dev.json, computing resolution rates, token costs, and latency.
Strictly respects test set isolation boundaries.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from agent.eval_patch import EvalPatchResult, evaluate_patch
from agent.graph import retrieve_context_node
from agent.llm import LLMProvider, MockLLMProvider, create_llm_provider
from agent.react_loop import run_react_agent
from agent.repair_loop import run_repair_loop
from agent.tools import RepoInspector
from agent.zero_shot import solve_issue_zero_shot
from dataset.config import RepoConfig, load_config
from dataset.verify_tasks import git as repo_git
from dataset.verify_tasks import sh as repo_sh

logger = logging.getLogger(__name__)


@dataclass
class TaskEvalSummary:
    """Evaluation summary for a single benchmark task."""

    task_id: str
    strategy: str
    resolved: bool
    applied: bool
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    error: str | None = None


@dataclass
class BenchmarkReport:
    """Aggregated benchmark report across evaluated tasks."""

    strategy: str
    total_tasks: int
    resolved_tasks: int
    resolve_rate: float
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_cost_usd: float
    results: list[TaskEvalSummary]


def _run_eval_fn(
    eval_fn: Callable[..., EvalPatchResult],
    task: dict[str, Any],
    patch: str,
    repo_dir: Path | str,
    config: RepoConfig | None,
) -> EvalPatchResult:
    if config is not None:
        return eval_fn(task, patch, repo_dir=repo_dir, config=config)
    return eval_fn(task, patch, repo_dir=repo_dir)


def evaluate_task_strategy(
    task: dict[str, Any],
    strategy: str,
    llm: LLMProvider,
    code_context: str = "",
    repo_dir: Path | str = "data/marimo",
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
    initial_context: str = "",
    config: RepoConfig | None = None,
    max_turns: int = 10,
) -> TaskEvalSummary:
    """Evaluate a single task using the designated agent strategy."""
    task_id = str(task.get("pr_id") or task.get("pr_number") or task.get("pr") or task.get("id") or "unknown")

    try:
        if strategy == "zero_shot":
            res = solve_issue_zero_shot(
                task=task,
                code_context=code_context,
                llm=llm,
                repo_dir=repo_dir,
            )
            if not res.success or not res.patch:
                return TaskEvalSummary(
                    task_id=task_id,
                    strategy=strategy,
                    resolved=False,
                    applied=False,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    cost_usd=res.cost_usd,
                    error=res.error or "Failed to produce patch",
                )
            eval_res = _run_eval_fn(eval_fn, task, res.patch, repo_dir, config)
            return TaskEvalSummary(
                task_id=task_id,
                strategy=strategy,
                resolved=eval_res.resolved,
                applied=eval_res.applied,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                cost_usd=res.cost_usd,
                error=eval_res.apply_error or eval_res.test_error,
            )

        elif strategy == "repair_loop":
            # Initial patch via zero shot
            zero_res = solve_issue_zero_shot(
                task=task,
                code_context=code_context,
                llm=llm,
                repo_dir=repo_dir,
            )
            initial_patch = zero_res.patch or ""
            def _eval_with_config(t: dict[str, Any], p: str, repo_dir: Path | str = repo_dir) -> EvalPatchResult:
                return _run_eval_fn(eval_fn, t, p, repo_dir, config)

            repair_res = run_repair_loop(
                task=task,
                initial_patch=initial_patch,
                llm=llm,
                max_retries=2,
                repo_dir=repo_dir,
                eval_fn=_eval_with_config,
                initial_error=zero_res.error,
            )
            total_prompt = zero_res.prompt_tokens + repair_res.prompt_tokens
            total_completion = zero_res.completion_tokens + repair_res.completion_tokens
            total_cost = zero_res.cost_usd + repair_res.cost_usd
            final_eval = repair_res.history[-1].result if repair_res.history else None
            return TaskEvalSummary(
                task_id=task_id,
                strategy=strategy,
                resolved=repair_res.resolved,
                applied=final_eval.applied if final_eval else False,
                prompt_tokens=total_prompt,
                completion_tokens=total_completion,
                cost_usd=total_cost,
                error=final_eval.apply_error or final_eval.test_error if final_eval else None,
            )

        elif strategy == "react":
            inspector = RepoInspector(repo_root=Path(repo_dir))
            react_res = run_react_agent(
                task=task,
                llm=llm,
                inspector=inspector,
                max_turns=max_turns,
                initial_context=initial_context,
                source_prefix=config.paths.source_prefix if config else "",
                test_prefix=config.paths.test_prefix if config else "",
            )
            if not react_res.patch:
                return TaskEvalSummary(
                    task_id=task_id,
                    strategy=strategy,
                    resolved=False,
                    applied=False,
                    prompt_tokens=react_res.telemetry.total_prompt_tokens,
                    completion_tokens=react_res.telemetry.total_completion_tokens,
                    cost_usd=react_res.telemetry.total_cost_usd,
                    error="No patch generated by react loop",
                )
            eval_res = _run_eval_fn(eval_fn, task, react_res.patch, repo_dir, config)
            return TaskEvalSummary(
                task_id=task_id,
                strategy=strategy,
                resolved=eval_res.resolved,
                applied=eval_res.applied,
                prompt_tokens=react_res.telemetry.total_prompt_tokens,
                completion_tokens=react_res.telemetry.total_completion_tokens,
                cost_usd=react_res.telemetry.total_cost_usd,
                error=eval_res.apply_error or eval_res.test_error,
            )

        elif strategy == "react_repair":
            inspector = RepoInspector(repo_root=Path(repo_dir))
            src_prefix = config.paths.source_prefix if config else ""
            tst_prefix = config.paths.test_prefix if config else ""
            react_res = run_react_agent(
                task=task,
                llm=llm,
                inspector=inspector,
                max_turns=max_turns,
                initial_context=initial_context,
                source_prefix=src_prefix,
                test_prefix=tst_prefix,
            )

            def _eval_with_config(t: dict[str, Any], p: str, repo_dir: Path | str = repo_dir) -> EvalPatchResult:
                return _run_eval_fn(eval_fn, t, p, repo_dir, config)

            repair_res = run_repair_loop(
                task=task,
                initial_patch=react_res.patch or "",
                llm=llm,
                max_retries=3,
                repo_dir=repo_dir,
                eval_fn=_eval_with_config,
                initial_error=react_res.error,
                source_prefix=src_prefix,
                test_prefix=tst_prefix,
            )
            final_eval = repair_res.history[-1].result if repair_res.history else None
            return TaskEvalSummary(
                task_id=task_id,
                strategy=strategy,
                resolved=repair_res.resolved,
                applied=final_eval.applied if final_eval else False,
                prompt_tokens=react_res.telemetry.total_prompt_tokens + repair_res.prompt_tokens,
                completion_tokens=react_res.telemetry.total_completion_tokens + repair_res.completion_tokens,
                cost_usd=react_res.telemetry.total_cost_usd + repair_res.cost_usd,
                error=final_eval.apply_error or final_eval.test_error if final_eval else None,
            )

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    except Exception as exc:  # noqa: BLE001
        logger.error(f"Error evaluating task {task_id}: {exc}")
        return TaskEvalSummary(
            task_id=task_id,
            strategy=strategy,
            resolved=False,
            applied=False,
            prompt_tokens=0,
            completion_tokens=0,
            cost_usd=0.0,
            error=str(exc),
        )


def _task_id(task: dict[str, Any]) -> str:
    return str(task.get("pr_id") or task.get("pr_number") or task.get("pr") or task.get("id") or "unknown")


def _is_transient_error(summary: TaskEvalSummary) -> bool:
    if summary.resolved or not summary.error:
        return False
    err = summary.error.lower()
    return any(
        tok in err
        for tok in (
            "read timed out",
            "connect timeout",
            "connection",
            "429",
            "too many requests",
            "502",
            "503",
            "504",
        )
    )


def _build_report(strategy: str, summaries: list[TaskEvalSummary]) -> BenchmarkReport:
    total = len(summaries)
    resolved_count = sum(1 for s in summaries if s.resolved)
    resolve_rate = (resolved_count / total) if total > 0 else 0.0
    avg_prompt = (sum(s.prompt_tokens for s in summaries) / total) if total > 0 else 0.0
    avg_comp = (sum(s.completion_tokens for s in summaries) / total) if total > 0 else 0.0
    avg_cost = (sum(s.cost_usd for s in summaries) / total) if total > 0 else 0.0

    return BenchmarkReport(
        strategy=strategy,
        total_tasks=total,
        resolved_tasks=resolved_count,
        resolve_rate=round(resolve_rate, 4),
        avg_prompt_tokens=round(avg_prompt, 2),
        avg_completion_tokens=round(avg_comp, 2),
        avg_cost_usd=round(avg_cost, 6),
        results=summaries,
    )


def _write_report(out: Path, report: BenchmarkReport) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")


def _load_existing_summaries(out: Path) -> dict[str, TaskEvalSummary]:
    if not out.is_file():
        return {}
    try:
        data = json.loads(out.read_text(encoding="utf-8"))
        existing: dict[str, TaskEvalSummary] = {}
        for item in data.get("results", []):
            summary = TaskEvalSummary(**item)
            existing[summary.task_id] = summary
        return existing
    except (OSError, ValueError, TypeError) as exc:
        logger.warning(f"Could not load existing checkpoint {out}: {exc}")
        return {}


def run_benchmark(
    tasks_path: Path | str = "tasks/dev.json",
    strategy: str = "zero_shot",
    limit: int | None = None,
    llm: LLMProvider | None = None,
    output_path: Path | str = "data/eval_agent_results.json",
    eval_fn: Callable[..., EvalPatchResult] = evaluate_patch,
    repo_dir: Path | str = "data/marimo",
    retrieve_context: bool = False,
    config: RepoConfig | None = None,
    resume: bool = False,
    retry_errors: bool = False,
    use_worktree: bool = False,
    max_turns: int = 10,
) -> BenchmarkReport:
    """Run agent evaluation benchmark across dev tasks and save results."""
    path = Path(tasks_path)
    if "test.json" in path.name:
        raise ValueError(
            "Security violation: Benchmarking agents directly on held-out test split is strictly forbidden."
        )

    tasks: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    if limit is not None:
        tasks = tasks[:limit]

    provider = llm or MockLLMProvider()
    out = Path(output_path)
    existing_by_id = _load_existing_summaries(out) if (resume or retry_errors) else {}
    summaries_by_id: dict[str, TaskEvalSummary] = dict(existing_by_id)

    base_repo_path = Path(repo_dir)
    has_git_sandbox = (base_repo_path / ".git").is_dir()
    worktree_tmp_root: Path | None = None
    eval_repo_path = base_repo_path
    orig_branch: str | None = None
    if has_git_sandbox:
        if use_worktree:
            worktree_tmp_root = Path(tempfile.mkdtemp(prefix="issue_agent_wt_"))
            wt_dir = worktree_tmp_root / "repo"
            repo_git("worktree", "add", "--detach", str(wt_dir), "HEAD", cwd=base_repo_path)
            venv_src = base_repo_path / ".venv"
            venv_dst = wt_dir / ".venv"
            if venv_src.exists() and not venv_dst.exists():
                venv_dst.symlink_to(venv_src.resolve())
            eval_repo_path = wt_dir
        else:
            branch_proc = repo_sh(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=base_repo_path)
            if branch_proc.returncode == 0:
                orig_branch = branch_proc.stdout.strip()

    def _ordered_summaries() -> list[TaskEvalSummary]:
        ordered: list[TaskEvalSummary] = []
        for t in tasks:
            tid = _task_id(t)
            if tid in summaries_by_id:
                ordered.append(summaries_by_id[tid])
        return ordered

    try:
        for task in tasks:
            tid = _task_id(task)
            prev = existing_by_id.get(tid)
            if prev is not None and not (retry_errors and _is_transient_error(prev)):
                continue

            base_sha = task.get("base_sha")
            if has_git_sandbox and base_sha:
                repo_git("reset", "--hard", cwd=eval_repo_path)
                repo_git("clean", "-fdx", "-e", ".venv", cwd=eval_repo_path)
                repo_git("checkout", str(base_sha), cwd=eval_repo_path)

            code_context: Any = ""
            initial_context = ""
            if retrieve_context:
                ctx_state = retrieve_context_node({"task": task, "repo_dir": str(eval_repo_path)})
                snippets = ctx_state.get("snippets", [])
                if strategy in ("zero_shot", "repair_loop"):
                    code_context = snippets
                elif strategy in ("react", "react_repair") and snippets:
                    initial_context = "\n\n".join(s.format() for s in snippets[:5])
            summary = evaluate_task_strategy(
                task=task,
                strategy=strategy,
                llm=provider,
                code_context=code_context,
                repo_dir=eval_repo_path,
                eval_fn=eval_fn,
                initial_context=initial_context,
                config=config,
                max_turns=max_turns,
            )
            if prev is not None and _is_transient_error(summary):
                continue
            summaries_by_id[tid] = summary
            _write_report(out, _build_report(strategy, _ordered_summaries()))
    finally:
        if worktree_tmp_root is not None:
            try:
                repo_git("worktree", "remove", "--force", str(eval_repo_path), cwd=base_repo_path)
            except (RuntimeError, OSError) as exc:
                logger.warning(f"Failed to remove git worktree {eval_repo_path}: {exc}")
            shutil.rmtree(worktree_tmp_root, ignore_errors=True)
        elif has_git_sandbox and orig_branch and orig_branch != "HEAD":
            repo_git("reset", "--hard", cwd=eval_repo_path)
            repo_git("checkout", orig_branch, cwd=eval_repo_path)

    report = _build_report(strategy, _ordered_summaries())
    _write_report(out, report)
    return report


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Evaluate agent benchmark on dev split.")
    parser.add_argument("--tasks", default="tasks/dev.json", help="Path to dev tasks JSON")
    parser.add_argument(
        "--strategy",
        default="zero_shot",
        choices=["zero_shot", "repair_loop", "react", "react_repair"],
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of evaluated tasks")
    parser.add_argument("--repo-dir", default="data/marimo", help="Target repository directory")
    parser.add_argument("--config", default=None, help="Optional repo TOML config path")
    parser.add_argument("--provider", default="mock", choices=["mock", "ollama", "openai"], help="LLM provider")
    parser.add_argument("--model", default=None, help="LLM model name override")
    parser.add_argument("--base-url", default=None, help="Optional API base URL override")
    parser.add_argument(
        "--retrieve-context",
        action="store_true",
        help="Retrieve BM25 code snippets from --repo-dir for zero_shot and repair_loop",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing --out JSON by skipping already-evaluated tasks",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="Retry tasks in --out JSON that failed with transient/timeout errors",
    )
    parser.add_argument(
        "--llm-timeout",
        type=int,
        default=None,
        help="Optional per-request LLM HTTP timeout in seconds",
    )
    parser.add_argument(
        "--llm-max-retries",
        type=int,
        default=None,
        help="Optional per-request LLM retry count",
    )
    parser.add_argument(
        "--llm-stream",
        action="store_true",
        default=None,
        help="Enable SSE streaming for OpenAI-compatible completions",
    )
    parser.add_argument(
        "--llm-min-interval-s",
        type=float,
        default=None,
        help="Minimum seconds between consecutive LLM API requests",
    )
    parser.add_argument(
        "--fallback-model",
        action="append",
        default=None,
        help="Fallback model(s) to try if primary model fails with transient errors",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=10,
        help="Maximum ReAct turns for react/react_repair strategies",
    )
    parser.add_argument(
        "--worktree",
        action="store_true",
        help="Run evaluation inside an isolated temporary git worktree",
    )
    parser.add_argument("--out", default="data/eval_agent_results.json", help="Output path")
    args = parser.parse_args()

    llm = create_llm_provider(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        timeout=args.llm_timeout,
        max_retries=args.llm_max_retries,
        stream=args.llm_stream,
        min_interval_s=args.llm_min_interval_s,
        fallback_models=args.fallback_model,
    )
    cfg = load_config(args.config) if args.config else None
    report = run_benchmark(
        tasks_path=args.tasks,
        strategy=args.strategy,
        limit=args.limit,
        llm=llm,
        output_path=args.out,
        repo_dir=args.repo_dir,
        retrieve_context=args.retrieve_context,
        config=cfg,
        resume=args.resume,
        retry_errors=args.retry_errors,
        use_worktree=args.worktree,
        max_turns=args.max_turns,
    )
    print(f"Benchmark completed: {report.resolved_tasks}/{report.total_tasks} resolved ({report.resolve_rate:.1%})")


if __name__ == "__main__":
    main()
