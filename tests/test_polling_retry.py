from __future__ import annotations

import httpx
import pytest

from neurolinker_sdk import http, polling
from neurolinker_sdk.errors import NeuroLinkerAPIError


def _api_error(status_code: int, *, retry_after=None) -> NeuroLinkerAPIError:
    return NeuroLinkerAPIError(
        status_code=status_code,
        method="GET",
        url="https://api.test/request-status/r1",
        response_text='{"detail":"rate limited"}',
        response_json={"detail": "rate limited"},
        retry_after=retry_after,
    )


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


def test_raise_for_status_carries_retry_after(tmp_path):
    request = httpx.Request("GET", "https://api.test/request-status/r1")
    response = httpx.Response(
        429,
        request=request,
        headers={"Retry-After": "7"},
        json={"error": "Rate limit exceeded: 60 per 1 minute"},
    )
    with pytest.raises(NeuroLinkerAPIError) as exc_info:
        http._raise_for_status(response)
    err = exc_info.value
    assert err.status_code == 429
    assert err.retry_after == 7.0
    assert err.retry_after_seconds == 7.0


def test_parse_retry_after_rejects_invalid_values():
    assert http.parse_retry_after("12") == 12.0
    assert http.parse_retry_after("0") == 0.0
    assert http.parse_retry_after("-3") is None
    assert http.parse_retry_after("soon") is None
    assert http.parse_retry_after(None) is None


def test_sync_polling_honors_retry_after_header(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(polling.time, "time", clock.time)
    monkeypatch.setattr(polling.time, "sleep", clock.sleep)
    calls = 0

    def fetch():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _api_error(429, retry_after=2.5)
        return {"status": "completed"}

    result = polling.wait_for_terminal_status(
        fetch_status=fetch,
        extract_status=lambda r: r.get("status"),
        timeout_s=30,
        poll_interval_s=1,
        poll_max_interval_s=5,
    )
    assert result == {"status": "completed"}
    assert clock.sleeps == [2.5]


def test_sync_polling_backs_off_with_jitter_when_header_missing_or_invalid(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(polling.time, "time", clock.time)
    monkeypatch.setattr(polling.time, "sleep", clock.sleep)
    monkeypatch.setattr(polling.random, "uniform", lambda low, high: high)
    responses = [
        _api_error(429, retry_after=None),
        _api_error(429, retry_after=-1.0),
        {"status": "completed"},
    ]

    def fetch():
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    polling.wait_for_terminal_status(
        fetch_status=fetch,
        extract_status=lambda r: r.get("status"),
        timeout_s=30,
        poll_interval_s=1,
        poll_max_interval_s=5,
    )
    assert clock.sleeps == [1.0, 2.0]
    assert all(delay <= 5 for delay in clock.sleeps)


def test_sync_polling_repeated_429_times_out_with_last_good_status(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(polling.time, "time", clock.time)
    monkeypatch.setattr(polling.time, "sleep", clock.sleep)
    calls = 0

    def fetch():
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"status": "processing", "job_page_url": "https://app.test/jobs/r1"}
        raise _api_error(429, retry_after=1)

    with pytest.raises(TimeoutError) as exc_info:
        polling.wait_for_terminal_status(
            fetch_status=fetch,
            extract_status=lambda r: r.get("status"),
            timeout_s=3,
            poll_interval_s=1,
            poll_max_interval_s=5,
            identifier="request r1",
            timeout_context=lambda last: f" Job URL: {last['job_page_url']}" if last else "",
        )
    message = str(exc_info.value)
    assert "Last status" in message and "'status': 'processing'" in message
    assert "https://app.test/jobs/r1" in message
    assert all(delay <= 1 for delay in clock.sleeps)


def test_sync_polling_does_not_retry_unrelated_errors(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(polling.time, "time", clock.time)
    monkeypatch.setattr(polling.time, "sleep", clock.sleep)

    def fetch():
        raise _api_error(400)

    with pytest.raises(NeuroLinkerAPIError) as exc_info:
        polling.wait_for_terminal_status(
            fetch_status=fetch,
            extract_status=lambda r: r.get("status"),
            timeout_s=10,
            poll_interval_s=1,
            poll_max_interval_s=2,
        )
    assert exc_info.value.status_code == 400
    assert clock.sleeps == []


@pytest.mark.asyncio
async def test_async_polling_retries_429_then_returns_completed():
    calls = 0

    async def fetch():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise _api_error(429, retry_after=0.005)
        return {"status": "completed"}

    result = await polling.wait_for_terminal_status_async(
        fetch_status=fetch,
        extract_status=lambda r: r.get("status"),
        timeout_s=1,
        poll_interval_s=0.01,
        poll_max_interval_s=0.02,
    )
    assert result == {"status": "completed"}
    assert calls == 2


@pytest.mark.asyncio
async def test_async_polling_repeated_429_times_out_with_last_good_status():
    calls = 0

    async def fetch():
        nonlocal calls
        calls += 1
        if calls == 1:
            return {"status": "processing"}
        raise _api_error(429, retry_after=0.01)

    with pytest.raises(TimeoutError) as exc_info:
        await polling.wait_for_terminal_status_async(
            fetch_status=fetch,
            extract_status=lambda r: r.get("status"),
            timeout_s=0.06,
            poll_interval_s=0.01,
            poll_max_interval_s=0.02,
        )
    assert "'status': 'processing'" in str(exc_info.value)


@pytest.mark.asyncio
async def test_async_polling_does_not_retry_unrelated_errors():
    async def fetch():
        raise _api_error(500)

    with pytest.raises(NeuroLinkerAPIError) as exc_info:
        await polling.wait_for_terminal_status_async(
            fetch_status=fetch,
            extract_status=lambda r: r.get("status"),
            timeout_s=1,
            poll_interval_s=0.01,
            poll_max_interval_s=0.02,
        )
    assert exc_info.value.status_code == 500
