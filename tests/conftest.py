"""Shared test setup.

The suite has two kinds of tests:

- Unit tests need no credentials and no network. CI runs them on every pull
  request (the ``unit`` job).
- Live tests call a real NeuroLinker deployment. They skip unless the
  ``NEUROLINKER_*`` variables below are set, and CI runs them once per push to
  ``dev`` or ``main`` (the ``live`` job).

A full extraction takes minutes on the shared dev backend, so live tests do not
submit their own. They read one extraction made per pytest session
(``live_extraction``). Tests that mutate pipeline state get buckets created for
this session only, so two CI runs never re-chunk each other's data.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import pytest
from dotenv import load_dotenv

# Load .env before importing the SDK: its default base URL is read from the
# environment at import time.
load_dotenv()

from live_support import (  # noqa: E402
    drop_stale_test_collections,
    drop_test_collection,
    new_test_collection_name,
    pick_text_dense_model,
    text_dense_embeddings,
)

from neurolinker_sdk import NeuroLinker  # noqa: E402
from neurolinker_sdk.chunking import ByTitleConfig  # noqa: E402
from neurolinker_sdk.vector_store import VectorDBConfig  # noqa: E402

E2E_TIMEOUT_S = float(os.getenv("NEUROLINKER_E2E_TIMEOUT_S", "1800"))

# Names every resource this session creates, so leftovers can be traced to a run.
RUN_TAG = os.getenv("GITHUB_RUN_ID") or uuid.uuid4().hex[:8]


@dataclass(frozen=True)
class LiveExtraction:
    request_uid: str
    document_ids: tuple[str, ...]


def require_env(*names: str) -> None:
    """Skip the calling test or fixture unless every variable is set."""
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        pytest.skip(f"Set {', '.join(missing)} to run this live test.")


@pytest.fixture(scope="session")
def live_extraction() -> LiveExtraction:
    """One full extraction of NEUROLINKER_TEST_PDF_URL, shared by all live tests.

    It goes through the SDK's own submit, wait and parse helpers, so the
    minimal usage flow is exercised once per session.
    """
    require_env("NEUROLINKER_API_KEY", "NEUROLINKER_TEST_PDF_URL")
    with NeuroLinker.from_env(timeout_s=E2E_TIMEOUT_S) as client:
        submit = client.extraction.extract(
            urls=[os.environ["NEUROLINKER_TEST_PDF_URL"]],
            alias=f"sdk-e2e-{RUN_TAG}",
            description="SDK live test suite: shared extraction",
        )
        request_uid = client.extraction.extract_request_uid(submit)
        final = client.extraction.wait_for_request(request_uid, timeout_s=E2E_TIMEOUT_S)
        assert final.get("status") == "completed", f"Shared extraction did not complete: {final}"
        document_ids = client.extraction.extract_document_ids(final)
    assert document_ids, f"Shared extraction returned no document ids: {final}"
    return LiveExtraction(request_uid=request_uid, document_ids=tuple(document_ids))


@contextmanager
def _session_bucket(label: str, extraction: LiveExtraction) -> Iterator[str]:
    """Create a bucket holding the shared extraction, and delete it afterwards."""
    with NeuroLinker.from_env() as client:
        created = client.management.buckets.create(name=f"sdk-e2e-{label}-{RUN_TAG}")
        bucket_uid = created["bucket_uid"]
    try:
        with NeuroLinker.from_env() as client:
            client.management.buckets.add_sources(
                bucket_uid,
                sources=[
                    {
                        "request_uid": extraction.request_uid,
                        "doc_uids": list(extraction.document_ids),
                    }
                ],
            )
        yield bucket_uid
    finally:
        with NeuroLinker.from_env() as client:
            client.management.buckets.delete(bucket_uid)


def _chunk(client: NeuroLinker, bucket_uid: str) -> None:
    submit = client.chunking.jobs.create(
        bucket_uid=bucket_uid,
        chunking=ByTitleConfig(chunk_size=512, min_chunk_size=100),
    )
    final = client.chunking.jobs.wait(bucket_uid, submit["job_uid"])
    assert final.get("status") == "completed", f"Chunking did not complete: {final}"


def _embed(client: NeuroLinker, bucket_uid: str) -> None:
    model = pick_text_dense_model(client.embedding.list_models())
    submit = client.embedding.jobs.create(
        bucket_uid=bucket_uid,
        embeddings=text_dense_embeddings(model),
    )
    final = client.embedding.jobs.wait(bucket_uid, submit["job_uid"])
    assert final.get("status") == "completed", f"Embedding did not complete: {final}"


# Each kind of mutating test gets its own bucket, so no test ever re-chunks or
# re-embeds data another test is reading.


@pytest.fixture(scope="session")
def live_bucket(live_extraction: LiveExtraction) -> Iterator[str]:
    """Not chunked yet. The chunking tests chunk it."""
    with _session_bucket("chunking", live_extraction) as bucket_uid:
        yield bucket_uid


@pytest.fixture(scope="session")
def chunked_bucket(live_extraction: LiveExtraction) -> Iterator[str]:
    """Chunked once. The embedding tests embed it."""
    with _session_bucket("embedding", live_extraction) as bucket_uid:
        with NeuroLinker.from_env() as client:
            _chunk(client, bucket_uid)
        yield bucket_uid


@pytest.fixture(scope="session")
def embedded_bucket(live_extraction: LiveExtraction) -> Iterator[str]:
    """Chunked and embedded with dense text vectors. The vector-store tests load it."""
    with _session_bucket("vector", live_extraction) as bucket_uid:
        with NeuroLinker.from_env() as client:
            _chunk(client, bucket_uid)
            _embed(client, bucket_uid)
        yield bucket_uid


@pytest.fixture(scope="session")
def vector_db_config() -> VectorDBConfig:
    """The test vector DB. Drops what killed earlier runs left there."""
    require_env("NEUROLINKER_TEST_VECTOR_DB_URI", "NEUROLINKER_TEST_VECTOR_DB_API_KEY")
    uri = os.environ["NEUROLINKER_TEST_VECTOR_DB_URI"]
    api_key = os.environ["NEUROLINKER_TEST_VECTOR_DB_API_KEY"]
    try:
        dropped = drop_stale_test_collections(uri, api_key)
        if dropped:
            print(f"\n[vector db] dropped stale test collections: {dropped}")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[vector db] could not drop stale test collections: {exc}")
    return VectorDBConfig(uri=uri, api_key=api_key)


@pytest.fixture
def fresh_collection(
    request: pytest.FixtureRequest, vector_db_config: VectorDBConfig
) -> Iterator[str]:
    """Name of a collection that does not exist yet; dropped after the test."""
    name = new_test_collection_name(request.node.name)
    yield name
    try:
        drop_test_collection(vector_db_config.uri, vector_db_config.api_key, name)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[vector db] could not drop {name}: {exc}")
