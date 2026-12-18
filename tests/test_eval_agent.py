"""Unit tests for evals.eval_agent benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent.eval_patch import EvalPatchResult
from agent.llm import LLMResponse, MockLLMProvider
from evals.eval_agent import evaluate_task_strategy, run_benchmark


def test_held_out_test_set_isolation_guard(tmp_path: Path) -> None:
    test_json = tmp_path / "test.json"
    test_json.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="held-out test split is strictly forbidden"):
        run_benchmark(tasks_path=test_json)


def test_evaluate_task_strategy_zero_shot() -> None:
    task = {"pr_id": 123, "issue_title": "Fix bug", "issue_body": "Details"}
    mock_llm = MockLLMProvider(
        default_response="Here is the fix:\n```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n```"
    )
    mock_eval = MagicMock(return_value=EvalPatchResult(applied=True, resolved=True))

    summary = evaluate_task_strategy(
        task=task,
        strategy="zero_shot",
        llm=mock_llm,
        eval_fn=mock_eval,
    )
    assert summary.task_id == "123"
    assert summary.resolved
    assert summary.applied
    assert summary.error is None


def test_evaluate_task_strategy_repair_loop() -> None:
    task = {"pr_id": 456, "issue_title": "Bug", "issue_body": "Details"}
    mock_llm = MockLLMProvider(
        default_response="```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n```"
    )
    mock_eval = MagicMock(return_value=EvalPatchResult(applied=True, resolved=True))

    summary = evaluate_task_strategy(
        task=task,
        strategy="repair_loop",
        llm=mock_llm,
        eval_fn=mock_eval,
    )
    assert summary.task_id == "456"
    assert summary.resolved


def test_evaluate_task_strategy_react(tmp_path: Path) -> None:
    task = {"pr_id": 789, "issue_title": "Bug", "issue_body": "Details"}
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()

    mock_llm = MagicMock()
    mock_llm.complete.return_value = LLMResponse(
        content="I have solved it.\n```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n```",
        prompt_tokens=100,
        completion_tokens=40,
        cost_usd=0.001,
        model="mock",
    )
    mock_eval = MagicMock(return_value=EvalPatchResult(applied=True, resolved=True))

    summary = evaluate_task_strategy(
        task=task,
        strategy="react",
        llm=mock_llm,
        repo_dir=repo_dir,
        eval_fn=mock_eval,
    )
    assert summary.task_id == "789"
    assert summary.resolved


def test_run_benchmark_aggregation(tmp_path: Path) -> None:
    dev_json = tmp_path / "dev.json"
    tasks = [
        {"pr_id": 1, "issue_title": "Task 1", "issue_body": "desc 1"},
        {"pr_id": 2, "issue_title": "Task 2", "issue_body": "desc 2"},
    ]
    dev_json.write_text(json.dumps(tasks), encoding="utf-8")
    out_json = tmp_path / "out.json"

    mock_llm = MockLLMProvider(
        default_response="```diff\n--- a/foo.py\n+++ b/foo.py\n@@ -1 +1 @@\n-old\n+new\n```"
    )
    mock_eval = MagicMock(return_value=EvalPatchResult(applied=True, resolved=True))

    report = run_benchmark(
        tasks_path=dev_json,
        strategy="zero_shot",
        limit=2,
        llm=mock_llm,
        output_path=out_json,
        eval_fn=mock_eval,
    )

    assert report.total_tasks == 2
    assert report.resolved_tasks == 2
    assert report.resolve_rate == 1.0
    assert out_json.exists()


def test_main_cli_entrypoint(tmp_path: Path) -> None:
    dev_json = tmp_path / "dev.json"
    dev_json.write_text(json.dumps([{"pr_id": 1, "issue_title": "T"}]), encoding="utf-8")
    out_json = tmp_path / "out.json"

    with (
        patch("sys.argv", ["eval_agent.py", "--tasks", str(dev_json), "--out", str(out_json)]),
        patch("evals.eval_agent.evaluate_patch", return_value=EvalPatchResult(applied=True, resolved=True)),
    ):
        from evals.eval_agent import main
        main()

    assert out_json.exists()


def test_main_cli_provider_and_retrieve_context(tmp_path: Path) -> None:
    dev_json = tmp_path / "dev.json"
    dev_json.write_text(json.dumps([{"pr_number": 42, "issue_title": "Bug"}]), encoding="utf-8")
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "mod.py").write_text("def bug():\n    return 1\n", encoding="utf-8")
    out_json = tmp_path / "out_ctx.json"

    with (
        patch(
            "sys.argv",
            [
                "eval_agent.py",
                "--tasks",
                str(dev_json),
                "--repo-dir",
                str(repo_dir),
                "--provider",
                "mock",
                "--model",
                "custom-mock",
                "--retrieve-context",
                "--out",
                str(out_json),
            ],
        ),
        patch("evals.eval_agent.evaluate_patch", return_value=EvalPatchResult(applied=True, resolved=True)),
    ):
        from evals.eval_agent import main

        main()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["results"][0]["task_id"] == "42"


def test_evaluate_task_strategy_react_repair(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sandbox"
    repo_dir.mkdir()
    (repo_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    task = {"pr": 99, "issue_title": "Bug", "issue_body": "Fix x"}

    bad_edit = "```edit mod.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 0\n>>>>>>> REPLACE\n```"
    good_edit = "```edit mod.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```"
    llm = MockLLMProvider(responses=[bad_edit, good_edit])
    eval_calls: list[str] = []

    def _fake_eval(_t: dict, patch: str, repo_dir: Path | str = ".") -> EvalPatchResult:
        eval_calls.append(patch)
        if "+x = 2" in patch:
            return EvalPatchResult(applied=True, resolved=True)
        return EvalPatchResult(applied=True, resolved=False, test_error="AssertionError: expected 2")

    summary = evaluate_task_strategy(
        task=task,
        strategy="react_repair",
        llm=llm,
        repo_dir=repo_dir,
        eval_fn=_fake_eval,
    )
    assert summary.task_id == "99"
    assert summary.resolved is True
    assert len(eval_calls) == 2


def test_run_benchmark_resume_and_retry_errors(tmp_path: Path) -> None:
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(
        json.dumps([{"pr": 1}, {"pr": 2}, {"pr": 3}]),
        encoding="utf-8",
    )
    out_file = tmp_path / "out.json"
    out_file.write_text(
        json.dumps(
            {
                "strategy": "zero_shot",
                "total_tasks": 3,
                "resolved_tasks": 1,
                "resolve_rate": 0.3333,
                "avg_prompt_tokens": 10.0,
                "avg_completion_tokens": 5.0,
                "avg_cost_usd": 0.0,
                "results": [
                    {
                        "task_id": "1",
                        "strategy": "zero_shot",
                        "resolved": True,
                        "applied": True,
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "cost_usd": 0.0,
                        "error": None,
                    },
                    {
                        "task_id": "2",
                        "strategy": "zero_shot",
                        "resolved": False,
                        "applied": False,
                        "prompt_tokens": 10,
                        "completion_tokens": 0,
                        "cost_usd": 0.0,
                        "error": "Read timed out. (read timeout=180)",
                    },
                    {
                        "task_id": "3",
                        "strategy": "zero_shot",
                        "resolved": False,
                        "applied": False,
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "cost_usd": 0.0,
                        "error": "SEARCH block #1 did not match",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    seen: list[str] = []

    def _fake_eval(task: dict, *_args: object, **_kwargs: object) -> EvalPatchResult:
        seen.append(str(task["pr"]))
        return EvalPatchResult(applied=True, resolved=True)

    llm = MockLLMProvider(responses=["```diff\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n```"])
    report = run_benchmark(
        tasks_path=tasks_file,
        strategy="zero_shot",
        llm=llm,
        output_path=out_file,
        eval_fn=_fake_eval,
        repo_dir=tmp_path,
        retry_errors=True,
    )
    assert seen == ["2"]
    assert report.total_tasks == 3
    assert report.resolved_tasks == 2


def test_create_llm_provider_timeout_and_retries_override() -> None:
    from agent.llm import OpenAICompatibleProvider, create_llm_provider

    p = create_llm_provider("openai", model="m", timeout=45, max_retries=1)
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.timeout == 45
    assert p.max_retries == 1


def test_openai_provider_429_respects_retry_after() -> None:
    from unittest.mock import MagicMock

    from agent.llm import ChatMessage, OpenAICompatibleProvider

    rate_limited = MagicMock()
    rate_limited.status_code = 429
    rate_limited.headers = {"Retry-After": "12"}

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1},
    }

    p = OpenAICompatibleProvider(model="m", api_key="k", max_retries=1)
    with (
        patch("requests.post", side_effect=[rate_limited, ok_resp]),
        patch("agent.llm.time.sleep") as mock_sleep,
    ):
        out = p.complete([ChatMessage(role="user", content="hi")])

    assert out.content == "ok"
    mock_sleep.assert_called_once_with(12.0)


def test_openai_provider_handles_missing_content_key() -> None:
    from unittest.mock import MagicMock

    from agent.llm import ChatMessage, OpenAICompatibleProvider

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "choices": [{"message": {}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0},
    }

    p = OpenAICompatibleProvider(model="m", api_key="k", max_retries=0)
    with patch("requests.post", return_value=ok_resp):
        out = p.complete([ChatMessage(role="user", content="hi")])

    assert out.content == ""


def test_openai_provider_streaming_sse_assembly() -> None:
    from unittest.mock import MagicMock

    from agent.llm import ChatMessage, OpenAICompatibleProvider

    sse_resp = MagicMock()
    sse_resp.status_code = 200
    sse_resp.iter_lines.return_value = [
        'data: {"choices": [{"delta": {"content": "Hello "}}]}',
        'data: {"choices": [{"delta": {"content": "world"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}',
        "data: [DONE]",
    ]

    p = OpenAICompatibleProvider(model="m", api_key="k", stream=True, max_retries=0)
    with patch("requests.post", return_value=sse_resp) as mock_post:
        out = p.complete([ChatMessage(role="user", content="hi")])

    assert out.content == "Hello world"
    assert out.prompt_tokens == 10
    assert out.completion_tokens == 2
    assert mock_post.call_args.kwargs["stream"] is True


def test_create_llm_provider_stream_and_pacing_override() -> None:
    from agent.llm import OpenAICompatibleProvider, create_llm_provider

    p = create_llm_provider("openai", model="m", stream=True, min_interval_s=1.5)
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.stream is True
    assert p.min_interval_s == 1.5


def test_openai_provider_fallback_model_on_503_and_429() -> None:
    from unittest.mock import MagicMock

    from agent.llm import ChatMessage, OpenAICompatibleProvider

    err_503 = MagicMock()
    err_503.status_code = 503

    err_429 = MagicMock()
    err_429.status_code = 429
    err_429.headers = {"Retry-After": "1"}

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": "fallback ok"}}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 3},
    }

    p = OpenAICompatibleProvider(
        model="primary-m",
        api_key="k",
        max_retries=1,
        fallback_models=["backup-1", "backup-2"],
    )
    with (
        patch("requests.post", side_effect=[err_503, err_503, err_429, err_429, ok_resp]) as mock_post,
        patch("time.sleep"),
    ):
        out = p.complete([ChatMessage(role="user", content="hi")])

    assert out.content == "fallback ok"
    assert out.model == "backup-2"
    sent_models = [c.kwargs["json"]["model"] for c in mock_post.call_args_list]
    assert sent_models == ["primary-m", "primary-m", "backup-1", "backup-1", "backup-2"]


def test_openai_provider_fallback_model_on_timeout() -> None:
    from unittest.mock import MagicMock

    import requests

    from agent.llm import ChatMessage, OpenAICompatibleProvider

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {
        "choices": [{"message": {"content": "recovered"}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }

    p = OpenAICompatibleProvider(
        model="primary-m",
        api_key="k",
        max_retries=0,
        fallback_models=["backup-1"],
    )
    with patch("requests.post", side_effect=[requests.exceptions.Timeout("read timed out"), ok_resp]):
        out = p.complete([ChatMessage(role="user", content="hi")])

    assert out.content == "recovered"
    assert out.model == "backup-1"


def test_create_llm_provider_fallback_models() -> None:
    from agent.llm import OpenAICompatibleProvider, create_llm_provider

    p = create_llm_provider(
        "openai",
        model="primary-m",
        fallback_models=["primary-m", "backup-1", "backup-1", "backup-2"],
    )
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.fallback_models == ["backup-1", "backup-2"]


def test_run_benchmark_use_worktree_creates_and_cleans_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".venv").mkdir()

    tasks_file = tmp_path / "tasks.json"
    tasks_file.write_text(
        json.dumps(
            [
                {
                    "task_id": "t1",
                    "pr_number": 1,
                    "title": "Fix bug",
                    "problem_statement": "Fix it",
                    "base_sha": "abc123",
                    "test_files": ["tests/test_a.py"],
                }
            ]
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "out.json"
    seen_repo_dirs: list[Path] = []
    git_calls: list[tuple[tuple[Any, ...], Path | None]] = []

    def fake_repo_git(*args: Any, cwd: Path | None = None, **kwargs: Any) -> str:
        git_calls.append((args, cwd))
        if len(args) >= 4 and args[0] == "worktree" and args[1] == "add":
            Path(args[3]).mkdir(parents=True, exist_ok=True)
        return ""

    def fake_eval(patch: str, task: dict[str, Any], repo_dir: Path | str = "", **kwargs: Any) -> EvalPatchResult:
        seen_repo_dirs.append(Path(repo_dir))
        return EvalPatchResult(applied=True, resolved=True)

    with patch("evals.eval_agent.repo_git", side_effect=fake_repo_git):
        report = run_benchmark(
            tasks_path=tasks_file,
            strategy="zero_shot",
            llm=MockLLMProvider(default_response="```diff\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n```"),
            output_path=out_file,
            eval_fn=fake_eval,
            repo_dir=repo,
            use_worktree=True,
        )

    assert report.resolved_tasks == 1
    assert len(seen_repo_dirs) == 1
    wt_path = seen_repo_dirs[0]
    assert wt_path != repo
    assert not wt_path.exists()
    assert git_calls[0][0][:3] == ("worktree", "add", "--detach")
    assert git_calls[0][1] == repo
    assert git_calls[-1][0] == ("worktree", "remove", "--force", str(wt_path))
    assert git_calls[-1][1] == repo


def test_openai_provider_streaming_includes_usage_and_400_fallback() -> None:
    from agent.llm import ChatMessage, OpenAICompatibleProvider

    bad_400 = MagicMock()
    bad_400.status_code = 400

    sse_resp = MagicMock()
    sse_resp.status_code = 200
    sse_resp.iter_lines.return_value = [
        'data: {"choices": [{"delta": {"content": "ok"}}]}',
        'data: {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5}}',
        "data: [DONE]",
    ]

    p = OpenAICompatibleProvider(model="m", api_key="k", stream=True, max_retries=0)
    with patch("requests.post", side_effect=[bad_400, sse_resp]) as mock_post:
        out = p.complete([ChatMessage(role="user", content="hi")])

    assert out.content == "ok"
    assert out.prompt_tokens == 12
    assert out.completion_tokens == 5
    first_json = mock_post.call_args_list[0].kwargs["json"]
    second_json = mock_post.call_args_list[1].kwargs["json"]
    assert first_json["stream_options"] == {"include_usage": True}
    assert "stream_options" not in second_json


def test_react_repair_aggregates_repair_loop_tokens(tmp_path: Path) -> None:
    (tmp_path / "foo.py").write_text("x = 1\n", encoding="utf-8")
    turn_responses = [
        LLMResponse(
            content="```edit foo.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n```",
            prompt_tokens=100,
            completion_tokens=20,
            cost_usd=0.01,
            model="mock",
        ),
        LLMResponse(
            content="```edit foo.py\n<<<<<<< SEARCH\nx = 1\n=======\nx = 3\n>>>>>>> REPLACE\n```",
            prompt_tokens=250,
            completion_tokens=40,
            cost_usd=0.02,
            model="mock",
        ),
    ]
    llm = MagicMock()
    llm.complete.side_effect = turn_responses
    eval_mock = MagicMock(
        side_effect=[
            EvalPatchResult(applied=True, resolved=False, test_results={"t": "fail"}),
            EvalPatchResult(applied=True, resolved=True, test_results={"t": "pass"}),
        ]
    )
    summary = evaluate_task_strategy(
        task={"pr_id": 77, "issue_title": "Fix", "issue_body": "Details"},
        strategy="react_repair",
        llm=llm,
        repo_dir=tmp_path,
        eval_fn=eval_mock,
    )
    assert summary.resolved is True
    assert summary.prompt_tokens == 350
    assert summary.completion_tokens == 60
    assert summary.cost_usd == pytest.approx(0.02)
