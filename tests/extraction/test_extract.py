from __future__ import annotations

import json
import urllib.parse

import httpx
import pytest

from neurolinker_sdk import (
    AsyncNeuroLinker,
    NeuroLinker,
    NeuroLinkerConfigError,
)
from neurolinker_sdk.extraction.extract import EnrichmentMode


def _parse_form_blob(content: bytes) -> dict:
    """Extract the JSON form payload from the request body.

    httpx encodes the body as ``application/x-www-form-urlencoded`` when
    ``files`` is empty (urls-only mode), or as ``multipart/form-data`` when
    ``files`` is non-empty (documents mode). The handler captures raw bytes
    here, so we tolerate both.
    """
    decoded = content.decode("utf-8", errors="replace")
    if decoded.lstrip().startswith("form="):
        decoded_unquoted = urllib.parse.unquote_plus(decoded)
        return json.loads(decoded_unquoted[len("form="):])
    brace_start = decoded.find('{')
    assert brace_start != -1, f"No JSON payload found in body: {decoded[:200]}"
    depth = 0
    end = brace_start
    for i, ch in enumerate(decoded[brace_start:], start=brace_start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return json.loads(decoded[brace_start:end])


def test_extract_urls_mode_omits_enrichment_mode_by_default() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(
            200,
            json={"request_uid": "req-1", "status": "submitted"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.extraction.extract(urls=["https://example.com/a.pdf"])

    form = _parse_form_blob(captured["content"])
    assert "enrichment_mode" not in form
    assert form["documents_url"] == ["https://example.com/a.pdf"]


def test_enrichment_mode_has_only_base() -> None:
    assert [mode.value for mode in EnrichmentMode] == ["base"]


@pytest.mark.parametrize("mode", ["turbo", "TURBO"])
def test_extract_rejects_removed_turbo_enrichment_mode(mode: str) -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError, match="'base'"):
            client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                enrichment_mode=mode,  # type: ignore[arg-type]
            )


def test_extract_documents_mode_passes_enrichment_mode_base() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(
            200,
            json={"request_uid": "req-3", "status": "submitted"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.extraction.extract(
                documents=[("report.pdf", b"%PDF-fake-bytes%")],
                enrichment_mode=EnrichmentMode.BASE,
            )

    body = captured["content"].decode("utf-8", errors="replace")
    assert '"enrichment_mode": "base"' in body
    assert "report.pdf" in body


@pytest.mark.asyncio
async def test_extract_async_passes_enrichment_mode_base() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(
            200,
            json={"request_uid": "req-async", "status": "submitted"},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                enrichment_mode="base",
            )

    form = _parse_form_blob(captured["content"])
    assert form["enrichment_mode"] == "base"


@pytest.mark.asyncio
async def test_extract_async_rejects_removed_turbo_enrichment_mode() -> None:
    async with AsyncNeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError, match="'turbo' was removed"):
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                enrichment_mode="turbo",  # type: ignore[arg-type]
            )


def test_extract_rejects_invalid_enrichment_mode() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                enrichment_mode="ultra",  # type: ignore[arg-type]
            )


@pytest.mark.asyncio
async def test_extract_async_rejects_invalid_enrichment_mode() -> None:
    async with AsyncNeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                enrichment_mode="fast",  # type: ignore[arg-type]
            )


def _capture_sync_extract(**kwargs: object) -> bytes:
    captured: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(
            200, json={"request_uid": "req-t", "status": "PENDING"}, request=request
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.extraction.extract(**kwargs)  # type: ignore[arg-type]
    return captured["content"]


def test_extract_omits_table_reread_by_default() -> None:
    form = _parse_form_blob(_capture_sync_extract(urls=["https://example.com/a.pdf"]))
    assert "table_reread" not in form


@pytest.mark.parametrize("value", [True, False])
def test_extract_urls_mode_passes_table_reread(value: bool) -> None:
    form = _parse_form_blob(
        _capture_sync_extract(urls=["https://example.com/a.pdf"], table_reread=value)
    )
    assert form["table_reread"] is value


def test_extract_documents_mode_passes_table_reread_false() -> None:
    body = _capture_sync_extract(
        documents=[("report.pdf", b"%PDF-fake-bytes%")], table_reread=False
    ).decode("utf-8", errors="replace")
    assert '"table_reread": false' in body


@pytest.mark.asyncio
async def test_extract_async_passes_table_reread_false() -> None:
    captured: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(
            200, json={"request_uid": "req-a", "status": "PENDING"}, request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"], table_reread=False
            )

    form = _parse_form_blob(captured["content"])
    assert form["table_reread"] is False


def test_extract_rejects_non_bool_table_reread() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                table_reread="no",  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("mode", ["off", "standard", "max"])
def test_extract_urls_mode_passes_table_reread_mode(mode: str) -> None:
    form = _parse_form_blob(
        _capture_sync_extract(urls=["https://example.com/a.pdf"], table_reread_mode=mode)
    )
    assert form["table_reread_mode"] == mode
    assert "table_reread" not in form


def test_extract_documents_mode_passes_table_reread_mode_max() -> None:
    body = _capture_sync_extract(
        documents=[("report.pdf", b"%PDF-fake-bytes%")], table_reread_mode="max"
    ).decode("utf-8", errors="replace")
    assert '"table_reread_mode": "max"' in body
    assert "report.pdf" in body


def test_extract_omits_table_reread_mode_by_default() -> None:
    form = _parse_form_blob(
        _capture_sync_extract(urls=["https://example.com/a.pdf"], table_reread=True)
    )
    assert "table_reread_mode" not in form
    assert form["table_reread"] is True


def test_extract_accepts_table_reread_false_with_mode_off() -> None:
    form = _parse_form_blob(
        _capture_sync_extract(
            urls=["https://example.com/a.pdf"], table_reread=False, table_reread_mode="off"
        )
    )
    assert form["table_reread"] is False
    assert form["table_reread_mode"] == "off"


def test_extract_accepts_table_reread_true_with_mode_max() -> None:
    form = _parse_form_blob(
        _capture_sync_extract(
            urls=["https://example.com/a.pdf"], table_reread=True, table_reread_mode="max"
        )
    )
    assert form["table_reread"] is True
    assert form["table_reread_mode"] == "max"


@pytest.mark.parametrize("mode", ["ultra", "MAX", "", 1])
def test_extract_rejects_unknown_table_reread_mode(mode: object) -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError, match="'off', 'standard', 'max'"):
            client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                table_reread_mode=mode,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize("mode", ["standard", "max"])
def test_extract_rejects_table_reread_false_with_mode_on(mode: str) -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError, match="table_reread=False"):
            client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                table_reread=False,
                table_reread_mode=mode,  # type: ignore[arg-type]
            )


@pytest.mark.asyncio
async def test_extract_async_passes_table_reread_mode_max() -> None:
    captured: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(
            200, json={"request_uid": "req-am", "status": "PENDING"}, request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"], table_reread_mode="max"
            )

    form = _parse_form_blob(captured["content"])
    assert form["table_reread_mode"] == "max"


@pytest.mark.asyncio
async def test_extract_async_rejects_table_reread_false_with_mode_max() -> None:
    async with AsyncNeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError, match="table_reread=False"):
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                table_reread=False,
                table_reread_mode="max",
            )


@pytest.mark.asyncio
async def test_extract_async_rejects_unknown_table_reread_mode() -> None:
    async with AsyncNeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            await client.extraction.extract(
                urls=["https://example.com/a.pdf"],
                table_reread_mode="turbo",  # type: ignore[arg-type]
            )


def test_extract_fields_never_sends_table_reread() -> None:
    captured: dict[str, bytes] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["content"] = request.content
        return httpx.Response(200, json={"request_uid": "req-f"}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.extraction.extract_fields(
                json_schema={"type": "object", "properties": {"a": {"type": "string"}}},
                urls=["https://example.com/a.pdf"],
            )

    form = _parse_form_blob(captured["content"])
    assert "table_reread" not in form
    assert "table_reread_mode" not in form
