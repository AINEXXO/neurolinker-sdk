"""Helpers shared by the live tests and the fixtures in ``conftest.py``."""

from __future__ import annotations

import re
import time
import uuid

import httpx

from neurolinker_sdk.embedding import Content, EmbeddingVector

# Vector field written by the embedding tests and fixture, read by the vector-store tests.
EMBEDDING_FIELD = "text_dense_e2e"


def pick_text_dense_model(models_payload: dict) -> dict:
    """Return the first internal embedding model with dense text vectors."""
    models = models_payload.get("models")
    assert isinstance(models, list) and models, f"No internal embedding models: {models_payload}"
    for model in models:
        if "dense" in (model.get("vector_types") or []):
            return model
    raise AssertionError(f"No model with 'dense' vector_types in: {models}")


def text_dense_embeddings(model: dict) -> list[Content]:
    return [
        Content(
            content_type="text",
            inputs=["content"],
            vectors=[
                EmbeddingVector(
                    vector_type="dense",
                    field_name=EMBEDDING_FIELD,
                    model_name=model["name"],
                ),
            ],
        )
    ]


# --- Vector DB collections of the live tests --------------------------------
#
# Each vector-store test creates a collection no run has used, so the create
# path really runs, and drops it afterwards. The API cannot drop a collection,
# so the tests call the vector DB's REST API (Milvus / Zilliz v2) directly with
# the test credentials.

TEST_COLLECTION_PREFIX = "sdk_e2e_"
# A run's collections are dropped by the run itself. One killed before its
# teardown leaves them behind; the next run drops those older than this.
STALE_TEST_COLLECTION_AGE_S = 2 * 3600
_TEST_COLLECTION_RE = re.compile(rf"{TEST_COLLECTION_PREFIX}(\d+)_\w+")


def new_test_collection_name(label: str) -> str:
    """Return a collection name no other test or run uses.

    Args:
        label: Readable part of the name, e.g. the test name.

    Returns:
        ``sdk_e2e_<unix seconds>_<label>_<random>``, within Milvus name rules.
    """
    clean = re.sub(r"[^0-9a-zA-Z_]", "_", label)[:40]
    return f"{TEST_COLLECTION_PREFIX}{int(time.time())}_{clean}_{uuid.uuid4().hex[:6]}"


def _vector_db_request(uri: str, api_key: str, action: str, body: dict) -> dict:
    resp = httpx.post(
        f"{uri.rstrip('/')}/v2/vectordb/collections/{action}",
        headers={"Authorization": f"Bearer {api_key}"},
        json=body,
        timeout=30.0,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("code") != 0:
        raise RuntimeError(f"Vector DB {action} failed: {payload}")
    return payload


def drop_test_collection(uri: str, api_key: str, name: str) -> None:
    """Drop a collection made by the live tests.

    Args:
        uri: Vector DB URI.
        api_key: Vector DB API key.
        name: Collection name; it must come from ``new_test_collection_name``.

    Raises:
        ValueError: ``name`` is not a live-test collection.
    """
    if not _TEST_COLLECTION_RE.fullmatch(name):
        raise ValueError(f"Refusing to drop {name!r}: not a live-test collection")
    _vector_db_request(uri, api_key, "drop", {"collectionName": name})


def drop_stale_test_collections(uri: str, api_key: str) -> list[str]:
    """Drop live-test collections older than ``STALE_TEST_COLLECTION_AGE_S``.

    Args:
        uri: Vector DB URI.
        api_key: Vector DB API key.

    Returns:
        The names dropped.
    """
    now = time.time()
    dropped = []
    for name in _vector_db_request(uri, api_key, "list", {}).get("data") or []:
        match = _TEST_COLLECTION_RE.fullmatch(name)
        if match and now - int(match.group(1)) > STALE_TEST_COLLECTION_AGE_S:
            drop_test_collection(uri, api_key, name)
            dropped.append(name)
    return dropped
