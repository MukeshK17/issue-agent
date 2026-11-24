"""Shared GitHub API client utilities.

Provides authentication, session headers, pagination, and exponential backoff retry
handling for secondary rate limits and transient errors.
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Callable, Iterator
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

token: str | None = os.environ.get("GITHUB_TOKEN")
headers: dict[str, str] = {
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
}
if token:
    headers["Authorization"] = f"Bearer {token}"

RETRYABLE_STATUS_CODES = {403, 429, 500, 502, 503, 504}


def calculate_retry_delay(
    response: requests.Response | None,
    attempt: int,
    backoff_factor: float = 1.0,
    jitter: float = 0.5,
    max_delay: float = 60.0,
) -> float:
    """Calculate sleep delay for retries based on headers and exponential backoff."""
    if response is not None:
        # 1. Check Retry-After header
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(float(retry_after), max_delay)
            except ValueError:
                pass

        # 2. Check x-ratelimit-reset header
        reset_header = response.headers.get("x-ratelimit-reset")
        if reset_header:
            try:
                reset_time = float(reset_header)
                wait_seconds = max(0.0, reset_time - time.time())
                return min(wait_seconds, max_delay)
            except ValueError:
                pass

    # 3. Exponential backoff with jitter
    base_delay = backoff_factor * (2**attempt)
    jitter_val = random.uniform(0.0, jitter) if jitter > 0 else 0.0
    return float(min(base_delay + jitter_val, max_delay))


def get(
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 20,
    max_retries: int = 3,
    backoff_factor: float = 1.0,
    jitter: float = 0.5,
    sleep_func: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """Execute a GET request with configured headers, error checking, and rate-limit backoff."""
    attempt = 0
    while True:
        try:
            r = requests.get(url, headers=headers, params=params, timeout=timeout)
            if r.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                # If 403, only retry if it's rate-limiting or explicitly indicated
                if r.status_code == 403:
                    remaining = r.headers.get("x-ratelimit-remaining", "")
                    body = r.text.lower()
                    is_rate_limited = (
                        remaining == "0"
                        or "rate limit" in body
                        or "secondary rate limit" in body
                    )
                    if not is_rate_limited:
                        r.raise_for_status()
                        return r

                delay = calculate_retry_delay(
                    response=r,
                    attempt=attempt,
                    backoff_factor=backoff_factor,
                    jitter=jitter,
                )
                sleep_func(delay)
                attempt += 1
                continue

            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            # If network error or request failed and we still have retry attempts
            if attempt < max_retries and not isinstance(exc, requests.HTTPError):
                delay = calculate_retry_delay(
                    response=None,
                    attempt=attempt,
                    backoff_factor=backoff_factor,
                    jitter=jitter,
                )
                sleep_func(delay)
                attempt += 1
                continue
            raise


def paged(
    url: str | None,
    params: dict[str, Any] | None = None,
    limit: int | None = None,
    max_retries: int = 3,
    sleep_func: Callable[[float], None] = time.sleep,
) -> Iterator[dict[str, Any]]:
    """Yield items across pages, following GitHub's Link header with retry backoff."""
    params_dict: dict[str, Any] | None = dict(params or {}, per_page=100)
    n = 0
    while url:
        r = get(url, params_dict, max_retries=max_retries, sleep_func=sleep_func)
        for item in r.json():
            yield item
            n += 1
            if limit and n >= limit:
                return
        url = r.links.get("next", {}).get("url")
        params_dict = None
