from __future__ import annotations

import pytest
from pydantic import ValidationError

from neurolinker_sdk.embedding import Content, EmbeddingVector


def test_embedding_vector_rejects_reserved_item_prefix() -> None:
    with pytest.raises(ValidationError):
        EmbeddingVector(
            vector_type="dense",
            field_name="item_dense",
            model_name="ainexxo-bge-m3",
        )


def test_embedding_vector_rejects_reserved_chunk_prefix() -> None:
    with pytest.raises(ValidationError):
        EmbeddingVector(
            vector_type="dense",
            field_name="chunk_anything",
            model_name="ainexxo-bge-m3",
        )


def test_embedding_vector_accepts_internal_model_name() -> None:
    dense = EmbeddingVector(
        vector_type="dense",
        field_name="text_dense",
        model_name="ainexxo-bge-m3",
    )
    assert dense.field_name == "text_dense"


def test_embedding_vector_accepts_extra_fields() -> None:
    """Extra keys are model parameters the backend passes to the provider."""
    vector = EmbeddingVector.model_validate(
        {
            "vector_type": "dense",
            "field_name": "text_dense",
            "model_name": "voyage/voyage-3.5",
            "api_key": "pa-test",
            "input_type": "document",
        }
    )
    assert vector.model_dump(exclude_none=True)["input_type"] == "document"


def test_embedding_vector_batch_size_is_optional_and_omitted() -> None:
    vector = EmbeddingVector(
        vector_type="dense", field_name="text_dense", model_name="ainexxo-bge-m3"
    )
    assert vector.batch_size is None
    assert "batch_size" not in vector.model_dump(exclude_none=True)


def test_embedding_vector_accepts_positive_batch_size() -> None:
    vector = EmbeddingVector(
        vector_type="dense",
        field_name="text_dense",
        model_name="ainexxo-bge-m3",
        batch_size=32,
    )
    assert vector.model_dump(exclude_none=True)["batch_size"] == 32


@pytest.mark.parametrize("bad", [0, -1, True, "32", 3.0])
def test_embedding_vector_rejects_non_positive_int_batch_size(bad: object) -> None:
    """Backend rule (embedder._get_batch_size): a positive int, not a bool."""
    with pytest.raises(ValidationError):
        EmbeddingVector.model_validate(
            {
                "vector_type": "dense",
                "field_name": "text_dense",
                "model_name": "ainexxo-bge-m3",
                "batch_size": bad,
            }
        )


def test_content_rejects_unsupported_tables_alias() -> None:
    with pytest.raises(ValidationError):
        Content(
            content_type="tables",
            inputs=["data", "description"],
            vectors=[
                EmbeddingVector(
                    vector_type="dense",
                    field_name="table_dense",
                    model_name="ainexxo-bge-m3",
                ),
            ],
        )


def test_content_rejects_invalid_inputs_for_content_type() -> None:
    with pytest.raises(ValidationError):
        Content(
            content_type="text",
            inputs=["image_base64"],
            vectors=[
                EmbeddingVector(
                    vector_type="dense",
                    field_name="text_dense",
                    model_name="ainexxo-bge-m3",
                ),
            ],
        )


def test_content_builds_with_single_vector() -> None:
    content = Content(
        content_type="text",
        inputs=["content"],
        vectors=[
            EmbeddingVector(
                vector_type="dense",
                field_name="text_dense",
                model_name="ainexxo-bge-m3",
            ),
        ],
    )
    assert content.content_type == "text"


def test_content_rejects_empty_vectors_list() -> None:
    with pytest.raises(ValidationError):
        Content(
            content_type="text",
            inputs=["content"],
            vectors=[],
        )


def test_content_builds_with_multiple_vectors() -> None:
    content = Content(
        content_type="image",
        inputs=["image_base64", "description"],
        vectors=[
            EmbeddingVector(
                vector_type="dense",
                field_name="image_dense",
                model_name="jina_ai/jina-embeddings-v4",
                api_key="jina",
            ),
            EmbeddingVector(
                vector_type="dense",
                field_name="image_dense_2",
                model_name="jina_ai/jina-embeddings-v4",
                api_key="jina",
            ),
        ],
    )
    assert len(content.vectors) == 2


def test_embedding_vector_rejects_reserved_meta_prefix() -> None:
    with pytest.raises(ValidationError):
        EmbeddingVector(
            vector_type="dense",
            field_name="meta_dense",
            model_name="ainexxo-bge-m3",
        )


@pytest.mark.parametrize("inputs", [None, []])
def test_content_requires_at_least_one_input(inputs: list[str] | None) -> None:
    payload: dict[str, object] = {
        "content_type": "text",
        "vectors": [
            {"vector_type": "dense", "field_name": "text_dense", "model_name": "ainexxo-bge-m3"}
        ],
    }
    if inputs is not None:
        payload["inputs"] = inputs
    with pytest.raises(ValidationError):
        Content.model_validate(payload)
