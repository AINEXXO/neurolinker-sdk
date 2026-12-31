from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Dict, Optional, Tuple

import httpx

from .errors import NeuroLinkerAPIError


def parse_retry_after(value: Optional[str]) -> Optional[float]:
    """Parse an HTTP ``Retry-After`` header into seconds.

    Supports both delta-seconds and HTTP-date forms. Missing, negative or
    malformed values return None so callers can fall back to bounded backoff.

    Args:
        value: Raw header value.

    Returns:
        Delay in seconds, or None when invalid.
    """
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
        return None
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        delta = (when - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def _raise_for_status(resp: httpx.Response) -> None:
    if 200 <= resp.status_code < 300:
        return

    text = resp.text
    parsed: Optional[object] = None
    try:
        parsed = resp.json()
    except Exception:
        parsed = None

    retry_after = parse_retry_after(resp.headers.get("Retry-After"))
    raise NeuroLinkerAPIError(
        status_code=resp.status_code,
        method=resp.request.method,
        url=str(resp.request.url),
        response_text=text,
        response_json=parsed,
        retry_after=retry_after,
    )


def _json_headers(token: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }


def _build_url(base_url: str, path: str) -> str:
    # base_url should already be stripped of trailing slash.
    if not path.startswith("/"):
        path = "/" + path
    return base_url + path


def _coerce_files(
    documents: Optional[list[tuple[str, bytes]]],
) -> Optional[list[Tuple[str, Tuple[str, bytes, str]]]]:
    """
    Convert input documents into httpx 'files' format:
      files=[("documents", ("file0.pdf", b"...", "application/pdf")), ...]
    """
    if not documents:
        return None

    files: list[Tuple[str, Tuple[str, bytes, str]]] = []
    for idx, (filename, content) in enumerate(documents):
        safe_name = filename or f"document_{idx}.pdf"
        files.append(("documents", (safe_name, content, "application/pdf")))
    return files


def _encode_form_payload(
    urls: Optional[list[str]],
    alias: Optional[str],
    description: Optional[str] = None,
    json_schema: Optional[Dict[str, Any]] = None,
    enrichment_mode: Optional[str] = None,
    table_reread: Optional[bool] = None,
) -> str:
    """Build the JSON payload sent in the ``form`` field for multipart submissions.

    Used by both full extraction (``/v1/extract``) and field extraction
    (``/v1/extract-fields``):

    - ``documents_url``: list of URLs to download documents from (URL mode)
    - ``alias``: optional alias for the request
    - ``description``: optional description for the request
    - ``json_schema``: REQUIRED for ``/v1/extract-fields``, omitted for ``/v1/extract``
    - ``enrichment_mode``: optional Picture/Table enrichment mode (``"base"``).
      Only relevant for ``/v1/extract``; omitted when ``None`` so the backend uses its default.
    - ``table_reread``: optional table and chart re-read switch. Only relevant for
      ``/v1/extract``; omitted when ``None`` so the backend uses its default (``True``).
    """
    payload: Dict[str, Any] = {}

    if urls:
        payload["documents_url"] = urls
    if alias:
        payload["alias"] = alias
    if description:
        payload["description"] = description
    if json_schema is not None:
        payload["json_schema"] = json_schema
    if enrichment_mode is not None:
        payload["enrichment_mode"] = enrichment_mode
    if table_reread is not None:
        payload["table_reread"] = table_reread

    return json.dumps(payload)
