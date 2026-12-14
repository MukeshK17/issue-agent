"""Offline unit tests for evals.summarize_benchmarks."""

from __future__ import annotations

import json
from pathlib import Path

from evals.summarize_benchmarks import format_markdown_table, main, summarize_file


def test_summarize_file_and_markdown_table(tmp_path: Path) -> None:
    artifact = tmp_path / "eval_agent_demo.json"
    artifact.write_text(
        json.dumps(
            {
                "strategy": "react_repair",
                "results": [
                    {"task_id": "1", "applied": True, "resolved": True, "error": None},
                    {"task_id": "2", "applied": True, "resolved": False, "error": None},
                    {"task_id": "3", "applied": False, "resolved": False, "error": "429 Too Many Requests"},
                ],
            }
        ),
        encoding="utf-8",
    )

    row = summarize_file(artifact)
    assert row.total == 3
    assert row.applied == 2
    assert row.resolved == 1
    assert row.transient_errors == 1

    table = format_markdown_table([row])
    assert "`eval_agent_demo`" in table
    assert "**1 / 3 (33.3%)**" in table


def test_main_writes_output_file(tmp_path: Path) -> None:
    artifact = tmp_path / "eval_agent_x.json"
    artifact.write_text(json.dumps({"strategy": "react", "results": []}), encoding="utf-8")
    out_md = tmp_path / "summary.md"

    code = main([str(artifact), "--output", str(out_md)])
    assert code == 0
    assert out_md.is_file()
    assert "`eval_agent_x`" in out_md.read_text(encoding="utf-8")
