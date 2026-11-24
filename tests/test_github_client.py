"""Unit tests for dataset/github_client.py rate limiting and retry handling."""

import time
from unittest.mock import MagicMock, patch

import pytest
import requests

from dataset.github_client import calculate_retry_delay, get, paged


def make_mock_response(
    status_code: int = 200,
    headers: dict[str, str] | None = None,
    text: str = "",
    json_data: object = None,
) -> requests.Response:
    """Helper to construct a mock requests.Response."""
    r = requests.Response()
    r.status_code = status_code
    r.headers = requests.structures.CaseInsensitiveDict(headers or {})
    r._content = (text or "").encode("utf-8")
    if json_data is not None:
        r.json = MagicMock(return_value=json_data)  # type: ignore[method-assign]
    return r


def test_calculate_retry_delay_retry_after() -> None:
    resp = make_mock_response(429, headers={"Retry-After": "12"})
    delay = calculate_retry_delay(resp, attempt=0)
    assert delay == 12.0


def test_calculate_retry_delay_x_ratelimit_reset() -> None:
    now = time.time()
    resp = make_mock_response(403, headers={"x-ratelimit-reset": str(int(now + 25))})
    delay = calculate_retry_delay(resp, attempt=0)
    assert 20.0 <= delay <= 26.0


def test_calculate_retry_delay_exponential_fallback() -> None:
    delay = calculate_retry_delay(None, attempt=2, backoff_factor=1.0, jitter=0.0)
    assert delay == 4.0


def test_get_success_first_try() -> None:
    mock_resp = make_mock_response(200, json_data={"key": "val"})
    with patch("requests.get", return_value=mock_resp) as mock_get:
        res = get("https://api.github.com/test")
        assert res.status_code == 200
        assert res.json() == {"key": "val"}
        mock_get.assert_called_once()


def test_get_retry_on_429_then_success() -> None:
    resp_429 = make_mock_response(429, headers={"Retry-After": "2"})
    resp_200 = make_mock_response(200, json_data={"ok": True})
    sleep_calls: list[float] = []

    with patch("requests.get", side_effect=[resp_429, resp_200]):
        res = get(
            "https://api.github.com/test",
            max_retries=3,
            sleep_func=sleep_calls.append,
        )
        assert res.status_code == 200
        assert res.json() == {"ok": True}
        assert len(sleep_calls) == 1
        assert sleep_calls[0] == 2.0


def test_get_retry_on_403_rate_limit() -> None:
    resp_403 = make_mock_response(
        403,
        headers={"x-ratelimit-remaining": "0"},
        text="API rate limit exceeded",
    )
    resp_200 = make_mock_response(200, json_data={"recovered": True})
    sleep_calls: list[float] = []

    with patch("requests.get", side_effect=[resp_403, resp_200]):
        res = get(
            "https://api.github.com/test",
            max_retries=2,
            backoff_factor=0.1,
            jitter=0.0,
            sleep_func=sleep_calls.append,
        )
        assert res.status_code == 200
        assert res.json() == {"recovered": True}
        assert len(sleep_calls) == 1
        assert sleep_calls[0] == 0.1


def test_get_non_retryable_403_fails_immediately() -> None:
    resp_403 = make_mock_response(403, text="Forbidden repository access")
    sleep_calls: list[float] = []

    with patch("requests.get", return_value=resp_403):
        with pytest.raises(requests.HTTPError):
            get(
                "https://api.github.com/secret",
                max_retries=3,
                sleep_func=sleep_calls.append,
            )
        assert len(sleep_calls) == 0


def test_get_404_no_retry() -> None:
    resp_404 = make_mock_response(404, text="Not Found")
    sleep_calls: list[float] = []

    with patch("requests.get", return_value=resp_404):
        with pytest.raises(requests.HTTPError):
            get("https://api.github.com/none", sleep_func=sleep_calls.append)
        assert len(sleep_calls) == 0


def test_get_exhaust_retries_raises_http_error() -> None:
    resp_429 = make_mock_response(429, headers={"Retry-After": "1"})
    sleep_calls: list[float] = []

    with patch("requests.get", return_value=resp_429):
        with pytest.raises(requests.HTTPError):
            get("https://api.github.com/busy", max_retries=2, sleep_func=sleep_calls.append)
        assert len(sleep_calls) == 2


def test_get_network_exception_retry() -> None:
    resp_200 = make_mock_response(200, json_data={"status": "ok"})
    sleep_calls: list[float] = []

    with patch("requests.get", side_effect=[requests.ConnectionError("Network drop"), resp_200]):
        res = get("https://api.github.com/test", max_retries=2, sleep_func=sleep_calls.append)
        assert res.status_code == 200
        assert len(sleep_calls) == 1


def test_paged_pagination_and_limit() -> None:
    page1 = make_mock_response(
        200,
        headers={"Link": '<https://api.github.com/items?page=2>; rel="next"'},
        json_data=[{"id": 1}, {"id": 2}],
    )
    page2 = make_mock_response(
        200,
        json_data=[{"id": 3}, {"id": 4}],
    )

    with patch("requests.get", side_effect=[page1, page2]):
        items = list(paged("https://api.github.com/items"))
        assert len(items) == 4
        assert [i["id"] for i in items] == [1, 2, 3, 4]

    with patch("requests.get", side_effect=[page1, page2]):
        items_limited = list(paged("https://api.github.com/items", limit=3))
        assert len(items_limited) == 3
        assert [i["id"] for i in items_limited] == [1, 2, 3]
