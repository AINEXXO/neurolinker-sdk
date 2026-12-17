from __future__ import annotations

import json
from typing import Callable

import httpx
import pytest

from neurolinker_sdk import AsyncNeuroLinker, NeuroLinker, NeuroLinkerConfigError
from neurolinker_sdk.vector_store import (
    CollectionSchema,
    FieldDef,
    FieldMapping,
    VectorDBConfig,
)

BUCKET_UID = "bkt_00000000-0000-0000-0000-000000000000"
JOB_UID = "job_00000000-0000-0000-0000-000000000000"


def _collection() -> CollectionSchema:
    return CollectionSchema(
        name="neurolinker_docs",
        description="test",
        fields=[
            FieldDef(name="chunk_id", dtype="text", is_primary=True),
            FieldDef(name="content", dtype="text",
                     options={"enable_analyzer": True}),
            FieldDef(name="text_dense", dtype="dense_vector", dim=1024),
            FieldDef(name="text_sparse", dtype="sparse_vector"),
        ],
    )


def _vdb_config() -> VectorDBConfig:
    return VectorDBConfig(uri="https://example.zilliz.com", api_key="test-api-key")


def _field_mappings() -> list[FieldMapping]:
    return [
        FieldMapping(name="chunk_id", source="item_id"),
        FieldMapping(name="content", source="chunk_content"),
        FieldMapping(name="text_dense", source="text_dense_bge"),
        FieldMapping(name="text_sparse", source="text_sparse_splade"),
    ]


# ---------------------------------------------------------------------------
# collections.create
# ---------------------------------------------------------------------------


def test_collections_create_sync_sends_correct_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "message": "created", "collection": "neurolinker_docs",
                  "fields_count": 4, "already_existed": False},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.vector_store.collections.create(
                collection=_collection(),
                vector_db_config=_vdb_config(),
            )

    assert captured["method"] == "POST"
    assert captured["url"].endswith("/v1/vector-store/collections")
    body = captured["body"]
    assert body["collection"]["name"] == "neurolinker_docs"
    assert len(body["collection"]["fields"]) == 4
    assert body["collection"]["fields"][0]["is_primary"] is True
    assert body["collection"]["fields"][2]["dim"] == 1024
    # v2 wire shape: uri goes as endpoint, no namespace when none is given, no
    # top-level database.
    assert body["vector_db_config"] == {
        "endpoint": "https://example.zilliz.com",
        "timeout": 300,
        "api_key": "test-api-key",
    }
    assert "database" not in body
    assert set(body) == {"collection", "vector_db_config"}
    assert resp["already_existed"] is False


def test_collections_create_with_dict_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"success": True}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.vector_store.collections.create(
                collection={
                    "name": "c",
                    "fields": [{"name": "a", "dtype": "text"}],
                },
                vector_db_config={"uri": "https://example", "api_key": "k"},
                database="tenant_a",
            )

    assert captured["body"]["vector_db_config"]["namespace"] == "tenant_a"
    assert "database" not in captured["body"]


def test_collections_create_rejects_invalid_collection_dict() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        # dense_vector without dim
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.collections.create(
                collection={
                    "name": "c",
                    "fields": [{"name": "v", "dtype": "dense_vector"}],
                },
                vector_db_config={"uri": "https://x"},
            )


@pytest.mark.asyncio
async def test_collections_create_async() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(200, json={"success": True, "already_existed": True},
                              request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            resp = await client.vector_store.collections.create(
                collection=_collection(),
                vector_db_config=_vdb_config(),
            )

    assert captured["url"].endswith("/v1/vector-store/collections")
    assert resp["already_existed"] is True


# ---------------------------------------------------------------------------
# jobs.create
# ---------------------------------------------------------------------------


def test_jobs_create_sync_sends_correct_payload() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "job_uid": JOB_UID, "status": "pending",
                  "message": "queued", "bucket_uid": BUCKET_UID},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="neurolinker_docs",
                field_mappings=_field_mappings(),
                vector_db_config=_vdb_config(),
            )

    assert captured["url"].endswith("/v1/vector-store/jobs")
    body = captured["body"]
    assert body == {
        "bucket_uid": BUCKET_UID,
        "settings": {
            "collection_name": "neurolinker_docs",
            "vector_db_config": {
                "endpoint": "https://example.zilliz.com",
                "timeout": 300,
                "api_key": "test-api-key",
            },
            "field_mappings": [
                {"destination_field": "chunk_id", "source_field": "item_id"},
                {"destination_field": "content", "source_field": "chunk_content"},
                {"destination_field": "text_dense", "source_field": "text_dense_bge"},
                {"destination_field": "text_sparse", "source_field": "text_sparse_splade"},
            ],
        },
    }
    assert resp["job_uid"] == JOB_UID


def test_jobs_create_accepts_dict_field_mappings() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "job_uid": JOB_UID, "status": "pending",
                  "bucket_uid": BUCKET_UID},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="c",
                field_mappings=[{"name": "a", "source": "item_id"}],
                vector_db_config={"uri": "https://x"},
            )

    assert captured["body"]["settings"]["field_mappings"] == [
        {"destination_field": "a", "source_field": "item_id"},
    ]


def test_jobs_create_sends_field_mapping_dtype() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "job_uid": JOB_UID, "status": "pending",
                  "bucket_uid": BUCKET_UID},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="c",
                field_mappings=[
                    FieldMapping(name="issue_date", source="meta_issue_date", dtype="date"),
                    {"name": "tags", "source": "meta_tags", "dtype": "array"},
                    FieldMapping(name="chunk_id", source="item_id"),
                ],
                vector_db_config={"uri": "https://x"},
            )

    assert captured["body"]["settings"]["field_mappings"] == [
        {"destination_field": "issue_date", "source_field": "meta_issue_date", "dtype": "date"},
        {"destination_field": "tags", "source_field": "meta_tags", "dtype": "array"},
        {"destination_field": "chunk_id", "source_field": "item_id"},
    ]


def test_jobs_create_sends_vector_dtype_and_provider() -> None:
    """Backend v2 accepts a vector dtype on a mapping and an explicit provider."""
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "job_uid": JOB_UID, "status": "pending",
                  "bucket_uid": BUCKET_UID},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="c",
                field_mappings=[{"name": "v", "source": "text_dense", "dtype": "dense_vector"}],
                vector_db_config={"uri": "https://x", "provider": "milvus"},
            )

    settings = captured["body"]["settings"]
    assert settings["field_mappings"] == [
        {"destination_field": "v", "source_field": "text_dense", "dtype": "dense_vector"}
    ]
    assert settings["vector_db_config"] == {
        "endpoint": "https://x",
        "timeout": 300,
        "provider": "milvus",
    }


@pytest.mark.parametrize("source", ["item_content", "item_token_count"])
def test_jobs_create_rejects_removed_source_before_the_call(source: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - never reached
        raise AssertionError("the request must not be sent")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError, match="was removed"):
                client.vector_store.jobs.create(
                    bucket_uid=BUCKET_UID,
                    collection_name="c",
                    field_mappings=[{"name": "content", "source": source}],
                    vector_db_config={"uri": "https://x"},
                )


def test_collections_create_sends_new_dtypes_and_nullable() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"success": True}, request=request)

    collection = CollectionSchema(
        name="docs",
        fields=[
            FieldDef(name="item_id", dtype="text", is_primary=True),
            FieldDef(name="issue_date", dtype="date", nullable=True),
            FieldDef(name="tags", dtype="array", nullable=True),
            FieldDef(name="scores", dtype="number_array"),
        ],
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            client.vector_store.collections.create(
                collection=collection, vector_db_config=_vdb_config()
            )

    fields = {f["name"]: f for f in captured["body"]["collection"]["fields"]}
    assert fields["issue_date"]["dtype"] == "date"
    assert fields["issue_date"]["nullable"] is True
    assert fields["tags"]["dtype"] == "array"
    assert fields["scores"]["dtype"] == "number_array"
    assert fields["scores"]["nullable"] is False
    assert fields["item_id"]["nullable"] is False


def test_collections_create_rejects_nullable_vector_dict() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.collections.create(
                collection={
                    "name": "docs",
                    "fields": [
                        {"name": "v", "dtype": "dense_vector", "dim": 8, "nullable": True}
                    ],
                },
                vector_db_config=_vdb_config(),
            )


def test_jobs_create_rejects_empty_inputs() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.jobs.create(
                bucket_uid="",
                collection_name="c",
                field_mappings=_field_mappings(),
                vector_db_config=_vdb_config(),
            )
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="",
                field_mappings=_field_mappings(),
                vector_db_config=_vdb_config(),
            )
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="c",
                field_mappings=[],
                vector_db_config=_vdb_config(),
            )


def test_jobs_create_rejects_invalid_field_mapping() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="c",
                field_mappings=[{"name": "a"}],  # missing source
                vector_db_config=_vdb_config(),
            )


# ---------------------------------------------------------------------------
# jobs.get
# ---------------------------------------------------------------------------


def test_jobs_get_sync() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["method"] = request.method
        return httpx.Response(
            200,
            json={"job_uid": JOB_UID, "status": "completed", "bucket_uid": BUCKET_UID,
                  "collection_name": "c", "total_records": 42,
                  "started_at": "2024-01-01T00:00:00Z"},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            resp = client.vector_store.jobs.get(BUCKET_UID, JOB_UID)

    assert captured["method"] == "GET"
    assert captured["url"].endswith(f"/v1/vector-store/jobs/{BUCKET_UID}/{JOB_UID}")
    assert resp["status"] == "completed"
    assert resp["total_records"] == 42


def test_jobs_get_rejects_empty_job_uid() -> None:
    with NeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError):
            client.vector_store.jobs.get(BUCKET_UID, "")


# ---------------------------------------------------------------------------
# jobs.wait
# ---------------------------------------------------------------------------


def test_jobs_wait_sync_polls_until_terminal() -> None:
    statuses = iter([
        {"job_uid": JOB_UID, "status": "processing"},
        {"job_uid": JOB_UID, "status": "processing"},
        {"job_uid": JOB_UID, "status": "completed"},
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(statuses), request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(
            token="nl_dummy",
            http_client=http_client,
            timeout_s=5.0,
            poll_interval_s=0.0,
            poll_max_interval_s=0.0,
        ) as client:
            final = client.vector_store.jobs.wait(BUCKET_UID, JOB_UID)

    assert final["status"] == "completed"


def test_jobs_wait_sync_tolerates_404_transient() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(404, json={"detail": "job not yet created"}, request=request)
        return httpx.Response(200, json={"status": "completed"}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(
            token="nl_dummy",
            http_client=http_client,
            timeout_s=5.0,
            poll_interval_s=0.0,
            poll_max_interval_s=0.0,
        ) as client:
            final = client.vector_store.jobs.wait(BUCKET_UID, JOB_UID)

    assert final["status"] == "completed"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_jobs_wait_async_polls() -> None:
    statuses = iter([
        {"status": "processing"},
        {"status": "completed"},
    ])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(statuses), request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy",
            http_client=http_client,
            timeout_s=5.0,
            poll_interval_s=0.0,
            poll_max_interval_s=0.0,
        ) as client:
            final = await client.vector_store.jobs.wait(BUCKET_UID, JOB_UID)

    assert final["status"] == "completed"


@pytest.mark.asyncio
async def test_jobs_create_async() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "job_uid": JOB_UID, "status": "pending",
                  "bucket_uid": BUCKET_UID},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        async with AsyncNeuroLinker(
            token="nl_dummy", http_client=http_client, timeout_s=1.0
        ) as client:
            await client.vector_store.jobs.create(
                bucket_uid=BUCKET_UID,
                collection_name="neurolinker_docs",
                field_mappings=_field_mappings(),
                vector_db_config=_vdb_config(),
                database="tenant_a",
            )

    settings = captured["body"]["settings"]
    assert settings["vector_db_config"]["namespace"] == "tenant_a"
    assert settings["collection_name"] == "neurolinker_docs"
    assert "database" not in captured["body"]


# ---------------------------------------------------------------------------
# namespace / database (older name) on both calls
# ---------------------------------------------------------------------------


def _capture_body(call: Callable[[NeuroLinker], None]) -> dict:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={"success": True, "job_uid": JOB_UID, "status": "pending",
                  "bucket_uid": BUCKET_UID},
            request=request,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            call(client)
    return captured["body"]  # type: ignore[return-value]


def _load(client: NeuroLinker, vdb: object, **kwargs: object) -> None:
    client.vector_store.jobs.create(
        bucket_uid=BUCKET_UID,
        collection_name="c",
        field_mappings=[{"name": "a", "source": "item_id"}],
        vector_db_config=vdb,
        **kwargs,  # type: ignore[arg-type]
    )


def _create(client: NeuroLinker, vdb: object, **kwargs: object) -> None:
    client.vector_store.collections.create(
        collection={"name": "c", "fields": [{"name": "a", "dtype": "text"}]},
        vector_db_config=vdb,
        **kwargs,  # type: ignore[arg-type]
    )


def _wire_vdb(body: dict) -> dict:
    return body["settings"]["vector_db_config"] if "settings" in body else body["vector_db_config"]


@pytest.mark.parametrize("call", [_load, _create])
@pytest.mark.parametrize(
    ("vdb", "kwargs"),
    [
        ({"uri": "https://x", "namespace": "tenant_a"}, {}),
        ({"uri": "https://x"}, {"database": "tenant_a"}),
        ({"uri": "https://x", "namespace": "tenant_a"}, {"database": "tenant_a"}),
        (VectorDBConfig(uri="https://x", namespace="tenant_a"), {"database": ""}),
    ],
)
def test_namespace_or_database_is_sent_as_vector_db_config_namespace(
    call: Callable[..., None], vdb: object, kwargs: dict
) -> None:
    body = _capture_body(lambda client: call(client, vdb, **kwargs))
    assert _wire_vdb(body)["namespace"] == "tenant_a"
    assert "database" not in body


@pytest.mark.parametrize("call", [_load, _create])
def test_namespace_and_database_that_differ_are_rejected(call: Callable[..., None]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - never reached
        raise AssertionError("the request must not be sent")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            with pytest.raises(NeuroLinkerConfigError, match="Give the database once"):
                call(client, {"uri": "https://x", "namespace": "a"}, database="b")


@pytest.mark.parametrize("call", [_load, _create])
def test_provider_and_timeout_pass_through(call: Callable[..., None]) -> None:
    body = _capture_body(
        lambda client: call(
            client, {"uri": "https://x.qdrant.io", "provider": "qdrant", "timeout": 60}
        )
    )
    assert _wire_vdb(body) == {
        "endpoint": "https://x.qdrant.io",
        "timeout": 60,
        "provider": "qdrant",
    }


@pytest.mark.asyncio
async def test_async_namespace_conflict_is_rejected() -> None:
    async with AsyncNeuroLinker(token="nl_dummy", timeout_s=1.0) as client:
        with pytest.raises(NeuroLinkerConfigError, match="Give the database once"):
            await client.vector_store.collections.create(
                collection={"name": "c", "fields": [{"name": "a", "dtype": "text"}]},
                vector_db_config={"uri": "https://x", "namespace": "a"},
                database="b",
            )
