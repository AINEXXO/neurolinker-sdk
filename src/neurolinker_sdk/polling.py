from __future__ import annotations

import asyncio
import math
import random
import time
from typing import Any, Awaitable, Callable, Dict, FrozenSet, Optional

from .errors import NeuroLinkerAPIError

# Terminal states of the job services (chunking, embedding, vector store,
# evaluation): ``pending`` and ``processing`` are not terminal. Extraction
# requests have their own set (see ``extraction.module``) because they can also
# end ``partial``.
DEFAULT_TERMINAL_STATES: FrozenSet[str] = frozenset({"completed", "failed"})


def _format_timeout_message(
    identifier: str,
    timeout_s: float,
    last: Optional[Dict[str, Any]],
    timeout_context: Optional[Callable[[Optional[Dict[str, Any]]], str]],
) -> str:
    base = f"Timeout waiting for {identifier} after {timeout_s}s. Last status: {last}."
    if timeout_context is None:
        return base
    try:
        extra = timeout_context(last)
    except Exception:
        return base
    return f"{base}{extra}" if extra else base


def _valid_retry_after(value: Any) -> Optional[float]:
    """Return a usable Retry-After delay in seconds, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _backoff_delay(poll_interval_s: float, poll_max_interval_s: float, attempt: int) -> float:
    """Bounded exponential backoff with jitter for a rate-limited poll."""
    initial = max(0.0, float(poll_interval_s))
    maximum = max(initial, float(poll_max_interval_s))
    if maximum <= 0:
        return 0.0
    if initial <= 0:
        ceiling = maximum
    else:
        ceiling = min(maximum, initial * (2 ** min(max(attempt, 0), 10)))
    ceiling = max(0.0, min(ceiling, maximum))
    # Full-ish jitter in [half, full] of the bounded delay keeps retries from
    # thundering together while never exceeding the configured poll ceiling.
    return random.uniform(ceiling / 2.0, ceiling)


def _sleep_delay(delay: float, deadline: float) -> bool:
    """Sleep within the remaining deadline; return False if no time remains."""
    remaining = deadline - time.time()
    if remaining <= 0:
        return False
    time.sleep(min(max(0.0, delay), remaining))
    return True


async def _async_sleep_delay(delay: float, deadline: float) -> bool:
    """Async equivalent of ``_sleep_delay``; return False if deadline passed."""
    remaining = deadline - time.time()
    if remaining <= 0:
        return False
    await asyncio.sleep(min(max(0.0, delay), remaining))
    return True


def wait_for_terminal_status(
    *,
    fetch_status: Callable[[], Dict[str, Any]],
    extract_status: Callable[[Dict[str, Any]], Optional[str]],
    timeout_s: float,
    poll_interval_s: float,
    poll_max_interval_s: float,
    terminal_states: FrozenSet[str] = DEFAULT_TERMINAL_STATES,
    tolerate_404: bool = True,
    identifier: str = "<unknown>",
    timeout_context: Optional[Callable[[Optional[Dict[str, Any]]], str]] = None,
) -> Dict[str, Any]:
    """Poll ``fetch_status`` until a terminal state or timeout.

    A 429 is retried: the server's ``Retry-After`` delay is honored when valid,
    otherwise bounded exponential backoff with jitter is used. Retries never
    sleep past the caller's deadline; the last successful status is retained
    for the timeout message. Other API errors propagate immediately.
    """
    deadline = time.time() + timeout_s
    interval = poll_interval_s
    retry_attempt = 0
    last: Optional[Dict[str, Any]] = None

    while True:
        if time.time() >= deadline:
            break
        try:
            last = fetch_status()
        except NeuroLinkerAPIError as exc:
            if tolerate_404 and exc.status_code == 404:
                if not _sleep_delay(interval, deadline):
                    break
                interval = min(poll_max_interval_s, interval * 1.5)
                continue
            if exc.status_code == 429:
                retry_after = _valid_retry_after(getattr(exc, "retry_after", None))
                if retry_after is not None:
                    delay = retry_after
                    retry_attempt = 0
                else:
                    delay = _backoff_delay(poll_interval_s, poll_max_interval_s, retry_attempt)
                    retry_attempt += 1
                if not _sleep_delay(delay, deadline):
                    break
                continue
            raise

        retry_attempt = 0
        status = extract_status(last)
        if status in terminal_states:
            return last

        if not _sleep_delay(interval, deadline):
            break
        interval = min(poll_max_interval_s, interval * 1.2)

    raise TimeoutError(
        _format_timeout_message(identifier, timeout_s, last, timeout_context)
    )


async def wait_for_terminal_status_async(
    *,
    fetch_status: Callable[[], Awaitable[Dict[str, Any]]],
    extract_status: Callable[[Dict[str, Any]], Optional[str]],
    timeout_s: float,
    poll_interval_s: float,
    poll_max_interval_s: float,
    terminal_states: FrozenSet[str] = DEFAULT_TERMINAL_STATES,
    tolerate_404: bool = True,
    identifier: str = "<unknown>",
    timeout_context: Optional[Callable[[Optional[Dict[str, Any]]], str]] = None,
) -> Dict[str, Any]:
    """Async counterpart of :func:`wait_for_terminal_status`."""
    deadline = time.time() + timeout_s
    interval = poll_interval_s
    retry_attempt = 0
    last: Optional[Dict[str, Any]] = None

    while True:
        if time.time() >= deadline:
            break
        try:
            last = await fetch_status()
        except NeuroLinkerAPIError as exc:
            if tolerate_404 and exc.status_code == 404:
                if not await _async_sleep_delay(interval, deadline):
                    break
                interval = min(poll_max_interval_s, interval * 1.5)
                continue
            if exc.status_code == 429:
                retry_after = _valid_retry_after(getattr(exc, "retry_after", None))
                if retry_after is not None:
                    delay = retry_after
                    retry_attempt = 0
                else:
                    delay = _backoff_delay(poll_interval_s, poll_max_interval_s, retry_attempt)
                    retry_attempt += 1
                if not await _async_sleep_delay(delay, deadline):
                    break
                continue
            raise

        retry_attempt = 0
        status = extract_status(last)
        if status in terminal_states:
            return last

        if not await _async_sleep_delay(interval, deadline):
            break
        interval = min(poll_max_interval_s, interval * 1.2)

    raise TimeoutError(
        _format_timeout_message(identifier, timeout_s, last, timeout_context)
    )
