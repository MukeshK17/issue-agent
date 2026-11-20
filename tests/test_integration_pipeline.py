"""End-to-end integration test for git snapshot extraction, AST chunking, and BM25 retrieval."""

import json
import subprocess
from pathlib import Path

from dataset.config import PathSettings, RepoConfig, RepositorySettings
from evals.eval_retrieval import evaluate_retrieval
from retrieval.bm25 import BM25Index
from retrieval.chunking import chunk_file
from retrieval.snapshot import get_repo_snapshot


def test_full_retrieval_pipeline_e2e_against_real_git_repo(tmp_path: Path) -> None:
    """Verify snapshot extraction, AST chunking, BM25 indexing, and evaluation on a real git repo."""
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Initialize an actual git repository
    subprocess.run(["git", "init", "-b", "main"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@test.local"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "CI Tester"], cwd=repo_dir, check=True, capture_output=True)

    # 2. Add realistic Python source files
    src_dir = repo_dir / "marimo"
    src_dir.mkdir(parents=True, exist_ok=True)

    router_code = (
        "class HTTPRouter:\n"
        "    def __init__(self) -> None:\n"
        "        self.routes: dict[str, str] = {}\n\n"
        "    def match_route(self, path: str) -> str:\n"
        "        if path not in self.routes:\n"
        "            raise KeyError(f'Route not found: {path}')\n"
        "        return self.routes[path]\n"
    )
    (src_dir / "router.py").write_text(router_code, encoding="utf-8")

    utils_code = (
        "def format_response(status: int, body: str) -> dict[str, str]:\n"
        "    return {'status': str(status), 'body': body}\n"
    )
    (src_dir / "utils.py").write_text(utils_code, encoding="utf-8")

    # Commit initial state
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "feat: add router and utils"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )

    commit_sha = (
        subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
        .stdout.strip()
    )

    # 3. Create RepoConfig
    config = RepoConfig(
        repository=RepositorySettings(owner="test-org", repo="sample_repo"),
        paths=PathSettings(source_prefix="marimo/", test_prefix="tests/", data_dir=str(repo_dir)),
    )

    # 4. Extract real git commit snapshot
    snapshot = get_repo_snapshot(
        repo_path=repo_dir,
        commit_sha=commit_sha,
        path_filter=config.is_python_source,
    )
    assert "marimo/router.py" in snapshot
    assert "marimo/utils.py" in snapshot

    # 5. AST chunking over real snapshot files
    all_chunks = []
    for file_path, content in snapshot.items():
        all_chunks.extend(chunk_file(file_path, content, strategy="ast"))

    assert len(all_chunks) >= 2
    router_chunks = [c for c in all_chunks if c.path == "marimo/router.py"]
    assert any("HTTPRouter" in c.chunk_id for c in router_chunks)

    # 6. Index into BM25 and search
    index = BM25Index(all_chunks)
    query = "KeyError in match_route when route is missing from HTTPRouter"
    ranked_files = [f for f, _ in index.rank_files(query, top_k=5)]
    assert len(ranked_files) >= 1
    assert ranked_files[0] == "marimo/router.py"

    # 7. Test evaluation harness execution and structured JSON output
    tasks = [
        {
            "task_id": "test-task-1",
            "pr": 1001,
            "base_sha": commit_sha,
            "issue_title": "HTTPRouter raises KeyError for unmatched paths",
            "issue_body": "match_route should handle missing routes gracefully.",
            "source_files": ["marimo/router.py"],
        }
    ]
    tasks_file = tmp_path / "dev.json"
    tasks_file.write_text(json.dumps(tasks), encoding="utf-8")
    out_file = tmp_path / "results" / "eval_integration.json"

    metrics = evaluate_retrieval(
        tasks_path=tasks_file,
        repo_path=repo_dir,
        strategy="ast",
        config=config,
        output_path=out_file,
    )

    assert metrics["Recall@1"] == 1.0
    assert metrics["HitRate@1"] == 1.0
    assert metrics["MRR"] == 1.0
    assert out_file.exists()

    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["summary"]["Recall@1"] == 1.0
    assert payload["tasks"][0]["first_hit_rank"] == 1
    assert payload["tasks"][0]["ground_truth_files"] == ["marimo/router.py"]
