"""Live GitHub issue ingestion client and task normalizer.

Fetches open GitHub issues and their discussion comments via the shared
rate-limit-aware GitHub client and normalizes them into task dictionaries
for autonomous agent solving (`solve_issue_zero_shot` and `run_react_agent`).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from dataset import github_client

ISSUE_URL_REGEX = re.compile(
    r"^https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/issues/(\d+)(?:[/?#].*)?$"
)
ISSUE_SHORT_REGEX = re.compile(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)#(\d+)$")


@dataclass(frozen=True)
class IssueRef:
    """Structured reference to a GitHub issue."""

    owner: str
    repo: str
    number: int

    @property
    def slug(self) -> str:
        """Canonical owner/repo#number identifier."""
        return f"{self.owner}/{self.repo}#{self.number}"

    @property
    def api_url(self) -> str:
        """GitHub REST API endpoint for the issue."""
        return f"https://api.github.com/repos/{self.owner}/{self.repo}/issues/{self.number}"


def parse_issue_ref(spec: str) -> IssueRef:
    """Parse a GitHub issue URL or `owner/repo#number` string into an IssueRef."""
    cleaned = spec.strip()
    url_match = ISSUE_URL_REGEX.match(cleaned)
    if url_match:
        return IssueRef(
            owner=url_match.group(1),
            repo=url_match.group(2),
            number=int(url_match.group(3)),
        )

    short_match = ISSUE_SHORT_REGEX.match(cleaned)
    if short_match:
        return IssueRef(
            owner=short_match.group(1),
            repo=short_match.group(2),
            number=int(short_match.group(3)),
        )

    raise ValueError(
        f"Invalid issue reference '{spec}'. Expected a GitHub issue URL or 'owner/repo#number'."
    )


def normalize_issue_payload(
    ref: IssueRef,
    issue_data: dict[str, Any],
    comments_data: list[dict[str, Any]] | None = None,
    base_sha: str = "HEAD",
    max_comment_chars: int = 1200,
    test_files: list[str] | None = None,
    fail_to_pass: list[str] | None = None,
    pass_to_pass: list[str] | None = None,
) -> dict[str, Any]:
    """Convert raw GitHub REST API issue and comment payloads into a normalized agent task."""
    if max_comment_chars < 0:
        raise ValueError(f"max_comment_chars must be >= 0, got {max_comment_chars}")
    if "pull_request" in issue_data:
        raise ValueError(f"{ref.slug} is a Pull Request, not a standalone issue.")

    title = str(issue_data.get("title") or "").strip() or f"Issue #{ref.number}"
    raw_body = str(issue_data.get("body") or "").strip()

    formatted_comments: list[str] = []
    for comment in comments_data or []:
        author = (comment.get("user") or {}).get("login", "unknown")
        body = str(comment.get("body") or "").strip()
        if not body:
            continue
        if len(body) > max_comment_chars:
            body = body[:max_comment_chars].rstrip() + "\n...[truncated]"
        formatted_comments.append(f"Comment by @{author}:\n{body}")

    discussion_block = (
        "## Discussion Comments\n" + "\n\n".join(formatted_comments)
        if formatted_comments
        else ""
    )
    issue_body_parts = [p for p in (raw_body, discussion_block) if p]
    combined_issue_body = "\n\n".join(issue_body_parts).strip()

    sections = [f"# {title}", combined_issue_body] if combined_issue_body else [f"# {title}"]
    problem_statement = "\n\n".join(sections).strip()

    labels = [
        str(lbl.get("name"))
        for lbl in issue_data.get("labels", [])
        if isinstance(lbl, dict) and lbl.get("name")
    ]

    return {
        "id": ref.slug,
        "issue_number": ref.number,
        "owner": ref.owner,
        "repo": ref.repo,
        "issue_title": title,
        "issue_body": combined_issue_body,
        "raw_issue_body": raw_body,
        "problem_statement": problem_statement,
        "labels": labels,
        "state": str(issue_data.get("state", "open")),
        "html_url": str(
            issue_data.get("html_url")
            or f"https://github.com/{ref.owner}/{ref.repo}/issues/{ref.number}"
        ),
        "base_sha": base_sha,
        "comments_count": len(formatted_comments),
        "test_files": list(test_files or []),
        "fail_to_pass": list(fail_to_pass or []),
        "pass_to_pass": list(pass_to_pass or []),
    }


def _next_link_url(response: Any) -> str | None:
    links = getattr(response, "links", None)
    if not isinstance(links, dict):
        return None
    next_entry = links.get("next")
    if isinstance(next_entry, dict):
        url = next_entry.get("url")
        return str(url) if url else None
    return None


def fetch_live_issue(
    spec: str,
    max_comments: int = 10,
    base_sha: str = "HEAD",
    http_get: Callable[..., Any] = github_client.get,
    test_files: list[str] | None = None,
    fail_to_pass: list[str] | None = None,
    pass_to_pass: list[str] | None = None,
    allow_closed: bool = False,
) -> dict[str, Any]:
    """Fetch a live GitHub issue and recent discussion comments, normalized for agent execution."""
    if max_comments < 0:
        raise ValueError(f"max_comments must be >= 0, got {max_comments}")

    ref = parse_issue_ref(spec)
    issue_resp = http_get(ref.api_url)
    issue_data: dict[str, Any] = issue_resp.json()

    issue_state = str(issue_data.get("state", "open")).lower()
    if not allow_closed and issue_state != "open":
        raise ValueError(f"{ref.slug} is {issue_state}; only open issues are accepted by default.")

    comments_data: list[dict[str, Any]] = []
    if max_comments > 0 and issue_data.get("comments", 0) > 0:
        next_url: str | None = f"{ref.api_url}/comments"
        params: dict[str, Any] | None = {
            "per_page": min(max_comments, 100),
            "sort": "created",
            "direction": "desc",
        }
        while next_url and len(comments_data) < max_comments:
            comments_resp = http_get(next_url, params=params) if params else http_get(next_url)
            params = None  # Subsequent Link URLs already encode query params
            raw_comments = comments_resp.json()
            if not isinstance(raw_comments, list) or not raw_comments:
                break
            comments_data.extend(raw_comments)
            next_url = _next_link_url(comments_resp)

        comments_data = comments_data[:max_comments]

    return normalize_issue_payload(
        ref=ref,
        issue_data=issue_data,
        comments_data=comments_data,
        base_sha=base_sha,
        test_files=test_files,
        fail_to_pass=fail_to_pass,
        pass_to_pass=pass_to_pass,
    )
