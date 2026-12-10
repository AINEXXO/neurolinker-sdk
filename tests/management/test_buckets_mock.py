from __future__ import annotations

import json

import httpx
import pytest

from neurolinker_sdk import (
    AsyncNeuroLinker,
    NeuroLinker,
    NeuroLinkerAPIError,
    NeuroLinkerConfigError,
)

BUCKET_UID = "bkt_00000000-0000-0000-0000-000000000000"
REQUEST_UID = "00000000-0000-4000-8000-000000000001"
REQUEST_UID_2 = "00000000-0000-4000-8000-000000000002"
DOC_UID_1 = "00000000-0000-4000-8000-0000000000d1"
DOC_UID_3 = "00000000-0000-4000-8000-0000000000d3"


def _no_http(_: httpx.Request) -> httpx.Response:
    raise AssertionError("HTTP call must not happen for client-side validation")


# ---------------------------------------------------------------------------
# create
# ---------------------------------------------------------------------------


def test_buckets_create_sync() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            201,
            json={"bucket_uid": BUCKET_UID, "name": "AI Papers Q1"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.management.buckets.create(name="AI Papers Q1")

    assert captured["method"] == "POST"
    assert captured["url"].endswith("/v1/management/buckets")
    assert captured["body"] == {"name": "AI Papers Q1"}
    assert resp["bucket_uid"] == BUCKET_UID


@pytest.mark.asyncio
async def test_buckets_create_async() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            201,
            json={"bucket_uid": BUCKET_UID, "name": "KB"},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            resp = await client.management.buckets.create(name="KB")

    assert captured["url"].endswith("/v1/management/buckets")
    assert captured["body"] == {"name": "KB"}
    assert resp["bucket_uid"] == BUCKET_UID


def test_buckets_create_rejects_empty_name() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not happen for client-side validation")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.create(name="")


# ---------------------------------------------------------------------------
# add_sources
# ---------------------------------------------------------------------------


def test_buckets_add_sources_sync_returns_none_on_204() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(204, request=request)

    sources = [
        {"request_uid": REQUEST_UID, "doc_uids": [DOC_UID_1, DOC_UID_3]},
        {"request_uid": REQUEST_UID_2, "doc_uids": None},
    ]

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            ret = client.management.buckets.add_sources(BUCKET_UID, sources=sources)

    assert ret is None
    assert captured["method"] == "POST"
    assert captured["url"].endswith(f"/v1/management/buckets/{BUCKET_UID}/sources")
    assert captured["body"] == {"sources": sources}


def test_buckets_add_sources_rejects_empty_list() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not happen for client-side validation")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.add_sources(BUCKET_UID, sources=[])


def test_buckets_add_sources_rejects_missing_request_uid() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not happen for client-side validation")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.add_sources(
                    BUCKET_UID, sources=[{"doc_uids": ["d"]}]
                )


@pytest.mark.parametrize(
    "source",
    [
        {"request_uid": "req_two"},
        {"request_uid": REQUEST_UID, "doc_uids": ["doc_1"]},
        {"request_uid": REQUEST_UID, "doc_uids": DOC_UID_1},
    ],
)
def test_buckets_add_sources_rejects_non_uuid_ids(source: dict) -> None:
    with httpx.Client(transport=httpx.MockTransport(_no_http)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.add_sources(BUCKET_UID, sources=[source])


@pytest.mark.parametrize("name", ["   ", "x" * 201])
def test_buckets_create_and_rename_reject_invalid_name(name: str) -> None:
    with httpx.Client(transport=httpx.MockTransport(_no_http)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.create(name=name)
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.rename(BUCKET_UID, name=name)


@pytest.mark.asyncio
async def test_buckets_create_async_rejects_too_long_name() -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_no_http)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            with pytest.raises(NeuroLinkerConfigError, match="200"):
                await client.management.buckets.create(name="x" * 201)


def test_buckets_create_accepts_200_char_name() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(201, json={"bucket_uid": BUCKET_UID, "name": "x"}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.management.buckets.create(name="x" * 200)

    assert captured["body"] == {"name": "x" * 200}


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------


def test_buckets_list_sync() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(
            200,
            json={"buckets": [{"bucket_uid": BUCKET_UID, "name": "KB", "sources_count": 1}]},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.management.buckets.list()

    assert captured["method"] == "GET"
    assert captured["url"].endswith("/v1/management/buckets")
    assert resp["buckets"][0]["bucket_uid"] == BUCKET_UID


# ---------------------------------------------------------------------------
# get
# ---------------------------------------------------------------------------


def test_buckets_get_sync() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={
                "bucket_uid": BUCKET_UID,
                "name": "KB",
                "user_uid": "usr_1",
                "created_at": "2026-04-24T00:00:00Z",
                "sources": [],
            },
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.management.buckets.get(BUCKET_UID)

    assert captured["url"].endswith(f"/v1/management/buckets/{BUCKET_UID}")
    assert resp["bucket_uid"] == BUCKET_UID


def test_buckets_get_rejects_empty_uid() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not happen for client-side validation")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.get("")


# ---------------------------------------------------------------------------
# delete
# ---------------------------------------------------------------------------


def test_buckets_delete_sync_returns_none_on_204() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(204, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            ret = client.management.buckets.delete(BUCKET_UID)

    assert ret is None
    assert captured["method"] == "DELETE"
    assert captured["url"].endswith(f"/v1/management/buckets/{BUCKET_UID}")


@pytest.mark.asyncio
async def test_buckets_delete_async_returns_none_on_204() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(204, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            ret = await client.management.buckets.delete(BUCKET_UID)

    assert ret is None


# ---------------------------------------------------------------------------
# rename
# ---------------------------------------------------------------------------


def test_buckets_rename_sync_sends_patch() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200, json={"bucket_uid": BUCKET_UID, "name": "Renamed"}, request=request
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.management.buckets.rename(BUCKET_UID, name="Renamed")

    assert captured["method"] == "PATCH"
    assert captured["url"].endswith(f"/v1/management/buckets/{BUCKET_UID}")
    assert captured["body"] == {"name": "Renamed"}
    assert resp == {"bucket_uid": BUCKET_UID, "name": "Renamed"}


@pytest.mark.asyncio
async def test_buckets_rename_async_sends_patch() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200, json={"bucket_uid": BUCKET_UID, "name": "KB 2"}, request=request
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            resp = await client.management.buckets.rename(BUCKET_UID, name="KB 2")

    assert captured["method"] == "PATCH"
    assert captured["body"] == {"name": "KB 2"}
    assert resp["name"] == "KB 2"


@pytest.mark.parametrize("bucket_uid,name", [("", "ok"), (BUCKET_UID, "")])
def test_buckets_rename_rejects_empty_inputs(bucket_uid: str, name: str) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not happen for client-side validation")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.rename(bucket_uid, name=name)


# ---------------------------------------------------------------------------
# remove_document
# ---------------------------------------------------------------------------

SOURCE_REQUEST_UID = "0b8e7c52-5d1e-4f0a-9a43-2f6f2f1c7a10"
SOURCE_DOC_UID = "6f3d1e2a-8b7c-4d5e-9f01-23456789abcd"


def test_buckets_remove_document_sync_sends_delete_with_json_body() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["content_type"] = request.headers.get("content-type")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(204, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            ret = client.management.buckets.remove_document(
                BUCKET_UID, request_uid=SOURCE_REQUEST_UID, doc_uid=SOURCE_DOC_UID
            )

    assert ret is None
    assert captured["method"] == "DELETE"
    assert captured["url"].endswith(f"/v1/management/buckets/{BUCKET_UID}/sources/document")
    assert captured["content_type"] == "application/json"
    assert captured["body"] == {"request_uid": SOURCE_REQUEST_UID, "doc_uid": SOURCE_DOC_UID}


@pytest.mark.asyncio
async def test_buckets_remove_document_async_sends_delete_with_json_body() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(204, request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            ret = await client.management.buckets.remove_document(
                BUCKET_UID, request_uid=SOURCE_REQUEST_UID, doc_uid=SOURCE_DOC_UID
            )

    assert ret is None
    assert captured["method"] == "DELETE"
    assert captured["url"].endswith(f"/v1/management/buckets/{BUCKET_UID}/sources/document")
    assert captured["body"] == {"request_uid": SOURCE_REQUEST_UID, "doc_uid": SOURCE_DOC_UID}


def _source_not_ready(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        409,
        json={"detail": "The extraction has not registered every document yet"},
        request=request,
    )


def test_buckets_remove_document_sync_surfaces_409() -> None:
    with httpx.Client(transport=httpx.MockTransport(_source_not_ready)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerAPIError) as exc_info:
                client.management.buckets.remove_document(
                    BUCKET_UID, request_uid=SOURCE_REQUEST_UID, doc_uid=SOURCE_DOC_UID
                )

    assert exc_info.value.status_code == 409
    assert exc_info.value.method == "DELETE"
    assert exc_info.value.response_json == {
        "detail": "The extraction has not registered every document yet"
    }


@pytest.mark.asyncio
async def test_buckets_remove_document_async_surfaces_409() -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(_source_not_ready)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            with pytest.raises(NeuroLinkerAPIError) as exc_info:
                await client.management.buckets.remove_document(
                    BUCKET_UID, request_uid=SOURCE_REQUEST_UID, doc_uid=SOURCE_DOC_UID
                )

    assert exc_info.value.status_code == 409


@pytest.mark.parametrize(
    "bucket_uid,request_uid,doc_uid",
    [
        ("", SOURCE_REQUEST_UID, SOURCE_DOC_UID),
        (BUCKET_UID, "", SOURCE_DOC_UID),
        (BUCKET_UID, SOURCE_REQUEST_UID, ""),
        (BUCKET_UID, "req_1", SOURCE_DOC_UID),
        (BUCKET_UID, SOURCE_REQUEST_UID, "doc_1"),
    ],
)
def test_buckets_remove_document_rejects_empty_inputs(
    bucket_uid: str, request_uid: str, doc_uid: str
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise AssertionError("HTTP call must not happen for client-side validation")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError):
                client.management.buckets.remove_document(
                    bucket_uid, request_uid=request_uid, doc_uid=doc_uid
                )
