from __future__ import annotations

import httpx
import pytest

from neurolinker_sdk import (
    AsyncNeuroLinker,
    NeuroLinker,
    NeuroLinkerAPIError,
    NeuroLinkerConfigError,
)

KEYS_PAYLOAD = {
    "keys": [
        {
            "name": "embedding-text_dense",
            "kind": "embedding",
            "service": "openai/text-embedding-3-small",
            "vector_field": "text_dense",
            "created_at": "2026-12-01T10:00:00Z",
            "updated_at": "2026-12-02T10:00:00Z",
        },
        {
            "name": "pinecone",
            "kind": "vector_db",
            "service": "pinecone",
            "vector_field": None,
            "created_at": "2026-11-20T09:00:00Z",
            "updated_at": None,
        },
    ]
}


def _no_http(_: httpx.Request) -> httpx.Response:
    raise AssertionError("HTTP call must not happen for client-side validation")


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def test_external_keys_list_sync() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(200, json=KEYS_PAYLOAD, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.management.external_keys.list()

    assert captured["method"] == "GET"
    assert captured["url"].endswith("/v1/management/external-keys")
    assert resp == KEYS_PAYLOAD


@pytest.mark.asyncio
async def test_external_keys_list_async() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(200, json=KEYS_PAYLOAD, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            resp = await client.management.external_keys.list()

    assert captured["method"] == "GET"
    assert captured["url"].endswith("/v1/management/external-keys")
    assert [k["name"] for k in resp["keys"]] == ["embedding-text_dense", "pinecone"]


def test_external_keys_list_surfaces_503() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": "Could not read the saved keys. Try again in a moment."},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerAPIError) as exc_info:
                client.management.external_keys.list()

    assert exc_info.value.status_code == 503


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


def test_external_keys_delete_sync_returns_none_on_204() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["content"] = request.content
        return httpx.Response(204, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            ret = client.management.external_keys.delete("embedding-text_dense")

    assert ret is None
    assert captured["method"] == "DELETE"
    assert captured["url"].endswith("/v1/management/external-keys/embedding-text_dense")
    assert captured["content"] == b""


@pytest.mark.asyncio
async def test_external_keys_delete_async_returns_none_on_204() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(204, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            ret = await client.management.external_keys.delete("pinecone")

    assert ret is None
    assert captured["method"] == "DELETE"
    assert captured["url"].endswith("/v1/management/external-keys/pinecone")


@pytest.mark.parametrize("name", ["", "a/b", "has space", "dot.name", "new\nline", None])
def test_external_keys_delete_rejects_invalid_name(name: object) -> None:
    with httpx.Client(transport=httpx.MockTransport(_no_http)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.external_keys.delete(name)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_external_keys_delete_async_rejects_invalid_name() -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_no_http)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            with pytest.raises(NeuroLinkerConfigError):
                await client.management.external_keys.delete("../buckets")
