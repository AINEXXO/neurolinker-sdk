import os
import uuid

import pytest

from neurolinker_sdk import AsyncNeuroLinker, NeuroLinker

TOKEN = os.getenv("NEUROLINKER_API_KEY")

pytestmark = pytest.mark.skipif(
    not TOKEN,
    reason="Set NEUROLINKER_API_KEY to run this E2E test.",
)


def _unique_name(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Buckets — sync + async
# ---------------------------------------------------------------------------


def test_e2e_management_buckets_crud_sync() -> None:
    name = _unique_name("sdk-e2e-bucket")
    bucket_uid = None

    with NeuroLinker.from_env() as client:
        try:
            # create
            created = client.management.buckets.create(name=name)
            bucket_uid = created.get("bucket_uid")
            assert isinstance(bucket_uid, str) and bucket_uid, f"Missing bucket_uid: {created}"

            # get
            got = client.management.buckets.get(bucket_uid)
            assert got.get("bucket_uid") == bucket_uid
            assert got.get("name") == name

            # list — must include the new bucket
            listed = client.management.buckets.list()
            buckets = listed.get("buckets") if isinstance(listed, dict) else None
            assert isinstance(buckets, list)
            assert any(
                isinstance(b, dict) and b.get("bucket_uid") == bucket_uid for b in buckets
            ), f"Created bucket {bucket_uid} not found in list response."
        finally:
            if bucket_uid:
                client.management.buckets.delete(bucket_uid)


@pytest.mark.asyncio
async def test_e2e_management_buckets_crud_async() -> None:
    name = _unique_name("sdk-e2e-bucket")
    bucket_uid = None

    async with AsyncNeuroLinker.from_env() as client:
        try:
            created = await client.management.buckets.create(name=name)
            bucket_uid = created.get("bucket_uid")
            assert isinstance(bucket_uid, str) and bucket_uid

            got = await client.management.buckets.get(bucket_uid)
            assert got.get("bucket_uid") == bucket_uid
            assert got.get("name") == name

            listed = await client.management.buckets.list()
            buckets = listed.get("buckets") if isinstance(listed, dict) else None
            assert isinstance(buckets, list)
            assert any(
                isinstance(b, dict) and b.get("bucket_uid") == bucket_uid for b in buckets
            )
        finally:
            if bucket_uid:
                await client.management.buckets.delete(bucket_uid)


# ---------------------------------------------------------------------------
# Buckets rename + remove_document (backend 1.4) — sync + async
# ---------------------------------------------------------------------------


def test_e2e_management_bucket_rename_and_remove_document_sync() -> None:
    bucket_uid = None

    with NeuroLinker.from_env() as client:
        try:
            created = client.management.buckets.create(name=_unique_name("sdk-e2e-rename"))
            bucket_uid = created["bucket_uid"]

            new_name = _unique_name("sdk-e2e-renamed")
            renamed = client.management.buckets.rename(bucket_uid, name=new_name)
            assert renamed == {"bucket_uid": bucket_uid, "name": new_name}
            assert client.management.buckets.get(bucket_uid)["name"] == new_name

            # A document of a request the bucket does not hold: the call
            # succeeds (204) and changes nothing.
            ret = client.management.buckets.remove_document(
                bucket_uid, request_uid=str(uuid.uuid4()), doc_uid=str(uuid.uuid4())
            )
            assert ret is None
            assert client.management.buckets.get(bucket_uid).get("sources") == []
        finally:
            if bucket_uid:
                client.management.buckets.delete(bucket_uid)


@pytest.mark.asyncio
async def test_e2e_management_bucket_rename_and_remove_document_async() -> None:
    bucket_uid = None

    async with AsyncNeuroLinker.from_env() as client:
        try:
            created = await client.management.buckets.create(
                name=_unique_name("sdk-e2e-rename")
            )
            bucket_uid = created["bucket_uid"]

            new_name = _unique_name("sdk-e2e-renamed")
            renamed = await client.management.buckets.rename(bucket_uid, name=new_name)
            assert renamed["name"] == new_name

            ret = await client.management.buckets.remove_document(
                bucket_uid, request_uid=str(uuid.uuid4()), doc_uid=str(uuid.uuid4())
            )
            assert ret is None
        finally:
            if bucket_uid:
                await client.management.buckets.delete(bucket_uid)


# ---------------------------------------------------------------------------
# External keys — read-only list + idempotent delete of a key that never existed
# ---------------------------------------------------------------------------


def test_e2e_management_external_keys_sync() -> None:
    with NeuroLinker.from_env() as client:
        listed = client.management.external_keys.list()
        assert isinstance(listed.get("keys"), list)
        for key in listed["keys"]:
            assert key.get("kind") in ("vector_db", "embedding")
            assert "api_key" not in key

        # Deleting a name that was never saved is a no-op (204).
        missing = f"sdk-e2e-missing-{uuid.uuid4().hex[:8]}"
        assert client.management.external_keys.delete(missing) is None


@pytest.mark.asyncio
async def test_e2e_management_external_keys_async() -> None:
    async with AsyncNeuroLinker.from_env() as client:
        listed = await client.management.external_keys.list()
        assert isinstance(listed.get("keys"), list)

        missing = f"sdk-e2e-missing-{uuid.uuid4().hex[:8]}"
        assert await client.management.external_keys.delete(missing) is None
