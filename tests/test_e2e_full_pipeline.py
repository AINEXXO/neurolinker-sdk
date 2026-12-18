from __future__ import annotations

import os
import uuid
from typing import Optional

import pytest
from live_support import EMBEDDING_FIELD, pick_text_dense_model, text_dense_embeddings

from neurolinker_sdk import NeuroLinker
from neurolinker_sdk.chunking import ByTitleConfig
from neurolinker_sdk.vector_store import (
    CollectionSchema,
    FieldDef,
    FieldMapping,
    VectorDBConfig,
)

VECTOR_DB_URI = os.getenv("NEUROLINKER_TEST_VECTOR_DB_URI")
VECTOR_DB_API_KEY = os.getenv("NEUROLINKER_TEST_VECTOR_DB_API_KEY")
VECTOR_DIM = int(os.getenv("NEUROLINKER_TEST_VECTOR_DIM", "1024"))

# Fixed collection name — re-runs are idempotent on the vector DB side
# (POST /collections returns ``already_existed=true``). Avoids accumulating
# test collections on managed clusters with low limits (e.g. Zilliz free tier).
COLLECTION_NAME = "sdk_full_e2e_stable"

pytestmark = pytest.mark.skipif(
    not (VECTOR_DB_URI and VECTOR_DB_API_KEY),
    reason=(
        "Set NEUROLINKER_TEST_VECTOR_DB_URI and NEUROLINKER_TEST_VECTOR_DB_API_KEY "
        "to run this E2E test."
    ),
)


def test_e2e_full_pipeline_sync(live_extraction) -> None:
    """Extraction -> bucket -> chunk -> embed -> vector_store, all in one go.

    The extraction is the session's shared one: submitting another would add
    minutes and exercise nothing new.
    """
    suffix = uuid.uuid4().hex[:8]
    bucket_name = f"sdk-full-e2e-{suffix}"

    bucket_uid: Optional[str] = None

    with NeuroLinker.from_env() as client:
        try:
            request_uid = live_extraction.request_uid
            doc_uids = list(live_extraction.document_ids)

            # ----------------------------------------------------------------
            # 1) Bucket — create then link the extraction request
            # ----------------------------------------------------------------
            created = client.management.buckets.create(name=bucket_name)
            bucket_uid = created.get("bucket_uid")
            assert isinstance(bucket_uid, str) and bucket_uid

            client.management.buckets.add_sources(
                bucket_uid,
                sources=[{"request_uid": request_uid, "doc_uids": doc_uids}],
            )

            # ----------------------------------------------------------------
            # 2) Chunking
            # ----------------------------------------------------------------
            chunk_submit = client.chunking.jobs.create(
                bucket_uid=bucket_uid,
                chunking=ByTitleConfig(chunk_size=512, min_chunk_size=100),
            )
            chunk_job_uid = chunk_submit.get("job_uid")
            assert isinstance(chunk_job_uid, str) and chunk_job_uid

            chunk_final = client.chunking.jobs.wait(bucket_uid, chunk_job_uid)
            assert chunk_final.get("status") == "completed", (
                f"Chunking did not complete: {chunk_final}"
            )

            # ----------------------------------------------------------------
            # 3) Embedding — internal text-dense model (no BYOK key)
            # ----------------------------------------------------------------
            model = pick_text_dense_model(client.embedding.list_models())
            embeddings = text_dense_embeddings(model)
            embed_submit = client.embedding.jobs.create(
                bucket_uid=bucket_uid,
                embeddings=embeddings,
            )
            embed_job_uid = embed_submit.get("job_uid")
            assert isinstance(embed_job_uid, str) and embed_job_uid

            embed_final = client.embedding.jobs.wait(bucket_uid, embed_job_uid)
            assert embed_final.get("status") == "completed", (
                f"Embedding did not complete: {embed_final}"
            )

            # ----------------------------------------------------------------
            # 4) Vector store — create collection (idempotent) + load job
            # ----------------------------------------------------------------
            collection = CollectionSchema(
                name=COLLECTION_NAME,
                description="Cross-module SDK E2E test collection",
                fields=[
                    FieldDef(name="chunk_id", dtype="text", is_primary=True),
                    FieldDef(name="content", dtype="text"),
                    FieldDef(name="text_dense", dtype="dense_vector", dim=VECTOR_DIM),
                ],
            )
            vdb = VectorDBConfig(uri=VECTOR_DB_URI, api_key=VECTOR_DB_API_KEY)

            create_resp = client.vector_store.collections.create(
                collection=collection, vector_db_config=vdb
            )
            assert create_resp.get("success") is True, create_resp

            load_submit = client.vector_store.jobs.create(
                bucket_uid=bucket_uid,
                collection_name=COLLECTION_NAME,
                field_mappings=[
                    FieldMapping(name="chunk_id", source="item_id"),
                    FieldMapping(name="content", source="chunk_content"),
                    FieldMapping(name="text_dense", source=EMBEDDING_FIELD),
                ],
                vector_db_config=vdb,
            )
            load_job_uid = load_submit.get("job_uid")
            assert isinstance(load_job_uid, str) and load_job_uid

            load_final = client.vector_store.jobs.wait(bucket_uid, load_job_uid)
            assert load_final.get("status") == "completed", (
                f"Vector-store load did not complete: {load_final}"
            )
            assert load_final.get("collection_name") == COLLECTION_NAME
        finally:
            if bucket_uid:
                try:
                    client.management.buckets.delete(bucket_uid)
                except Exception as exc:  # noqa: BLE001
                    print(f"\n[cleanup] delete bucket {bucket_uid}: {exc}")
