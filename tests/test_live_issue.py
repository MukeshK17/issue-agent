"""Unit tests for agent.live_issue GitHub issue ingestion client."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from agent.live_issue import fetch_live_issue, normalize_issue_payload, parse_issue_ref


def test_parse_issue_ref_url_and_short() -> None:
    ref_url = parse_issue_ref("https://github.com/marimo-team/marimo/issues/4210")
    assert ref_url.owner == "marimo-team"
    assert ref_url.repo == "marimo"
    assert ref_url.number == 4210
    assert ref_url.slug == "marimo-team/marimo#4210"

    ref_short = parse_issue_ref("pallets/flask#999")
    assert ref_short.owner == "pallets"
    assert ref_short.repo == "flask"
    assert ref_short.number == 999

    with pytest.raises(ValueError, match="Invalid issue reference"):
        parse_issue_ref("https://github.com/marimo-team/marimo/pull/123")
    with pytest.raises(ValueError, match="Invalid issue reference"):
        parse_issue_ref("invalid-spec")


def test_normalize_issue_payload_rejects_pr_and_truncates_comments() -> None:
    ref = parse_issue_ref("pallets/flask#12")
    with pytest.raises(ValueError, match="Pull Request"):
        normalize_issue_payload(ref, {"pull_request": {}, "title": "PR"})

    long_comment = "x" * 200
    task = normalize_issue_payload(
        ref=ref,
        issue_data={
            "title": "Crash on empty query",
            "body": "Steps to reproduce...",
            "labels": [{"name": "bug"}],
            "state": "open",
            "html_url": "https://github.com/pallets/flask/issues/12",
        },
        comments_data=[
            {"user": {"login": "alice"}, "body": long_comment},
            {"user": {"login": "bob"}, "body": "   "},
        ],
        base_sha="deadbeef",
        max_comment_chars=50,
    )

    assert task["id"] == "pallets/flask#12"
    assert task["issue_title"] == "Crash on empty query"
    assert task["labels"] == ["bug"]
    assert task["base_sha"] == "deadbeef"
    assert task["comments_count"] == 1
    assert "@alice" in task["problem_statement"]
    assert "...[truncated]" in task["problem_statement"]


def test_fetch_live_issue_with_mock_http() -> None:
    issue_resp = MagicMock()
    issue_resp.json.return_value = {
        "title": "Fix race condition",
        "body": "Worker crashes on shutdown.",
        "comments": 2,
        "labels": [{"name": "bug"}],
        "state": "open",
    }
    comments_resp = MagicMock()
    comments_resp.json.return_value = [
        {"user": {"login": "maintainer"}, "body": "Can reproduce on 3.12"},
        {"user": {"login": "reporter"}, "body": "Attached traceback"},
    ]

    def fake_get(url: str, **_kwargs: Any) -> MagicMock:
        if url.endswith("/comments"):
            return comments_resp
        return issue_resp

    task = fetch_live_issue(
        "https://github.com/marimo-team/marimo/issues/555",
        max_comments=5,
        http_get=fake_get,
    )
    assert task["issue_number"] == 555
    assert task["owner"] == "marimo-team"
    assert task["comments_count"] == 2
    assert "Can reproduce on 3.12" in task["problem_statement"]
