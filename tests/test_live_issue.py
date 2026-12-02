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
    assert "@alice" in task["issue_body"]
    assert task["raw_issue_body"] == "Steps to reproduce..."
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
    comments_resp.links = {}
    comments_resp.json.return_value = [
        {"user": {"login": "maintainer"}, "body": "Can reproduce on 3.12"},
        {"user": {"login": "reporter"}, "body": "Attached traceback"},
    ]

    captured_params: list[dict[str, Any] | None] = []

    def fake_get(url: str, **kwargs: Any) -> MagicMock:
        if url.endswith("/comments"):
            captured_params.append(kwargs.get("params"))
            return comments_resp
        return issue_resp

    task = fetch_live_issue(
        "https://github.com/marimo-team/marimo/issues/555",
        max_comments=5,
        http_get=fake_get,
        test_files=["tests/test_worker.py"],
        fail_to_pass=["tests.test_worker::test_shutdown"],
    )
    assert task["issue_number"] == 555
    assert task["owner"] == "marimo-team"
    assert task["comments_count"] == 2
    assert "Can reproduce on 3.12" in task["issue_body"]
    assert task["test_files"] == ["tests/test_worker.py"]
    assert task["fail_to_pass"] == ["tests.test_worker::test_shutdown"]
    assert captured_params[0] == {"per_page": 5, "sort": "created", "direction": "desc"}


def test_fetch_live_issue_paginates_over_100_comments() -> None:
    issue_resp = MagicMock()
    issue_resp.json.return_value = {"title": "Many comments", "body": "Body", "comments": 150}

    page1 = MagicMock()
    page1.json.return_value = [{"user": {"login": "u1"}, "body": f"c{i}"} for i in range(100)]
    page1.links = {"next": {"url": "https://api.github.com/repos/o/r/issues/1/comments?page=2"}}

    page2 = MagicMock()
    page2.json.return_value = [{"user": {"login": "u2"}, "body": f"c{100 + i}"} for i in range(50)]
    page2.links = {}

    def fake_get(url: str, **_kwargs: Any) -> MagicMock:
        if "page=2" in url:
            return page2
        if "/comments" in url:
            return page1
        return issue_resp

    task = fetch_live_issue("o/r#1", max_comments=120, http_get=fake_get)
    assert task["comments_count"] == 120
    assert "c119" in task["issue_body"]
    assert "c120" not in task["issue_body"]

    with pytest.raises(ValueError, match="max_comments must be >= 0"):
        fetch_live_issue("o/r#1", max_comments=-1, http_get=fake_get)
    with pytest.raises(ValueError, match="max_comment_chars must be >= 0"):
        normalize_issue_payload(parse_issue_ref("o/r#1"), {"title": "T"}, max_comment_chars=-1)

    closed_resp = MagicMock()
    closed_resp.json.return_value = {"title": "Old", "state": "closed", "comments": 3}
    with pytest.raises(ValueError, match="only open issues are accepted"):
        fetch_live_issue("o/r#2", http_get=lambda _u, **_kw: closed_resp)
    closed_task = fetch_live_issue("o/r#2", http_get=lambda _u, **_kw: closed_resp, allow_closed=True)
    assert closed_task["state"] == "closed"
