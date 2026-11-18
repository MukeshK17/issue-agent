"""Shared GitHub API client utilities.

Provides authentication, session headers, and pagination for dataset collection scripts.
"""

import os
from collections.abc import Iterator
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

# Future feature hook: Support multi-repository configuration files (e.g. configs/<repo>.toml)
# to configure repository name, authentication profiles, and API endpoint overrides.
token: str | None = os.environ.get("GITHUB_TOKEN")
headers: dict[str, str] = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
if token:
    headers["Authorization"] = f"Bearer {token}"


def get(url: str, params: dict[str, Any] | None = None, timeout: int = 20) -> requests.Response:
    """Execute a GET request with configured headers and error checking."""
    # Future feature hook: Add backoff/retry handling for secondary rate limits or network glitches.
    r = requests.get(url, headers=headers, params=params, timeout=timeout)
    r.raise_for_status()
    return r


def paged(
    url: str | None,
    params: dict[str, Any] | None = None,
    limit: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield items across pages, following GitHub's Link header."""
    params_dict: dict[str, Any] | None = dict(params or {}, per_page=100)
    n = 0
    while url:
        r = get(url, params_dict)
        for item in r.json():
            yield item
            n += 1
            if limit and n >= limit:
                return
        url = r.links.get("next", {}).get("url")
        params_dict = None  # the 'next' url already carries query parameters
