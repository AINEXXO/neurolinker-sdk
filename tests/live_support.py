"""Helpers shared by the live tests and the fixtures in ``conftest.py``."""

from __future__ import annotations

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
