from __future__ import annotations

import os

import pytest
from live_support import EMBEDDING_FIELD

from neurolinker_sdk import AsyncNeuroLinker, NeuroLinker
from neurolinker_sdk.polling import (
    wait_for_terminal_status,
    wait_for_terminal_status_async,
)
from neurolinker_sdk.vector_store import (
    CollectionSchema,
    FieldDef,
    FieldMapping,
    VectorDBConfig,
)

VECTOR_DIM = int(os.getenv("NEUROLINKER_TEST_VECTOR_DIM", "1024"))

# Strict: a "pending" must not satisfy the wait — we want to actually verify
# the load job ran on the user's vector DB.
_STRICT_TERMINAL = frozenset({"completed", "failed"})


def _extract_status(payload: dict) -> str | None:
    s = payload.get("status")
    return s if isinstance(s, str) else None


def _assert_created_then_idempotent(first: dict, second: dict) -> None:
    """The first create made the collection; the same create again is a no-op."""
    assert first.get("success") is True, first
    assert first.get("already_existed") is False, f"Collection existed before the test: {first}"
    assert second.get("success") is True, second
    assert second.get("already_existed") is True, f"Second create was not idempotent: {second}"


def _build_collection(name: str) -> CollectionSchema:
    return CollectionSchema(
        name=name,
        description="SDK E2E test collection",
        fields=[
            FieldDef(name="chunk_id", dtype="text", is_primary=True),
            FieldDef(name="content", dtype="text"),
            FieldDef(name="text_dense", dtype="dense_vector", dim=VECTOR_DIM),
        ],
    )


def _field_mappings() -> list[FieldMapping]:
    return [
        FieldMapping(name="chunk_id", source="item_id"),
        FieldMapping(name="content", source="chunk_content"),
        # The vector field written by the ``embedded_bucket`` fixture.
        FieldMapping(name="text_dense", source=EMBEDDING_FIELD),
    ]


def test_e2e_vector_store_full_flow_sync(
    vector_db_config: VectorDBConfig, embedded_bucket: str, fresh_collection: str
) -> None:
    name = fresh_collection
    with NeuroLinker.from_env() as client:
        # 1) create the collection, then create it again (idempotent)
        first = client.vector_store.collections.create(
            collection=_build_collection(name), vector_db_config=vector_db_config
        )
        second = client.vector_store.collections.create(
            collection=_build_collection(name), vector_db_config=vector_db_config
        )
        _assert_created_then_idempotent(first, second)
        print(f"[vector_store e2e] collection {name} created")

        # 2) submit load job
        submit = client.vector_store.jobs.create(
            bucket_uid=embedded_bucket,
            collection_name=name,
            field_mappings=_field_mappings(),
            vector_db_config=vector_db_config,
        )
        job_uid = submit.get("job_uid")
        assert isinstance(job_uid, str) and job_uid, f"Missing job_uid in submit response: {submit}"
        print(f"[vector_store e2e] submitted load job {job_uid}")

        # 3) strict wait
        final = wait_for_terminal_status(
            fetch_status=lambda: client.vector_store.jobs.get(embedded_bucket, job_uid),
            extract_status=_extract_status,
            timeout_s=1100.0,
            poll_interval_s=2.0,
            poll_max_interval_s=10.0,
            terminal_states=_STRICT_TERMINAL,
            identifier=f"vector-load job {job_uid}",
        )
        print(
            f"[vector_store e2e] final status: {final.get('status')}; "
            f"collection_name: {final.get('collection_name')}"
        )
        assert final.get("status") == "completed", f"Job not completed: {final}"
        assert final.get("collection_name") == name


@pytest.mark.asyncio
async def test_e2e_vector_store_full_flow_async(
    vector_db_config: VectorDBConfig, embedded_bucket: str, fresh_collection: str
) -> None:
    name = fresh_collection
    async with AsyncNeuroLinker.from_env() as client:
        first = await client.vector_store.collections.create(
            collection=_build_collection(name), vector_db_config=vector_db_config
        )
        second = await client.vector_store.collections.create(
            collection=_build_collection(name), vector_db_config=vector_db_config
        )
        _assert_created_then_idempotent(first, second)
        print(f"[vector_store e2e async] collection {name} created")

        submit = await client.vector_store.jobs.create(
            bucket_uid=embedded_bucket,
            collection_name=name,
            field_mappings=_field_mappings(),
            vector_db_config=vector_db_config,
        )
        job_uid = submit.get("job_uid")
        assert isinstance(job_uid, str) and job_uid
        print(f"[vector_store e2e async] submitted load job {job_uid}")

        async def _fetch() -> dict:
            return await client.vector_store.jobs.get(embedded_bucket, job_uid)

        final = await wait_for_terminal_status_async(
            fetch_status=_fetch,
            extract_status=_extract_status,
            timeout_s=1100.0,
            poll_interval_s=2.0,
            poll_max_interval_s=10.0,
            terminal_states=_STRICT_TERMINAL,
            identifier=f"vector-load job {job_uid}",
        )
        print(
            f"[vector_store e2e async] final status: {final.get('status')}; "
            f"collection_name: {final.get('collection_name')}"
        )
        assert final.get("status") == "completed", f"Job not completed: {final}"
        assert final.get("collection_name") == name
