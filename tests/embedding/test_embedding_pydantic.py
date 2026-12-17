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
            inputs=["content", "description"],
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
        inputs=["description", "content", "header_path"],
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


def _dense(field_name: str = "x_dense") -> EmbeddingVector:
    return EmbeddingVector(vector_type="dense", field_name=field_name, model_name="ainexxo-bge-m3")


@pytest.mark.parametrize("content_type", ["text", "table", "chart", "image"])
@pytest.mark.parametrize(
    "inputs",
    [["content"], ["description"], ["header_path"], ["description", "content", "header_path"]],
)
def test_content_every_item_type_accepts_the_three_inputs(
    content_type: str, inputs: list[str]
) -> None:
    """Backend v2: text, table, chart and image all take content, description, header_path."""
    content = Content(
        content_type=content_type,  # type: ignore[arg-type]
        inputs=inputs,
        vectors=[_dense()],
    )
    assert content.inputs == inputs


def test_content_accepts_chart_item_type() -> None:
    content = Content(content_type="chart", inputs=["description", "content"], vectors=[_dense()])
    assert content.model_dump()["content_type"] == "chart"


@pytest.mark.parametrize("content_type", ["text", "table", "chart", "image"])
@pytest.mark.parametrize(
    "removed", ["legend", "extracted_text", "image_base64", "data", "item_content"]
)
def test_content_rejects_removed_inputs(content_type: str, removed: str) -> None:
    with pytest.raises(ValidationError) as exc:
        Content(
            content_type=content_type,  # type: ignore[arg-type]
            inputs=["content", removed],
            vectors=[_dense()],
        )
    message = str(exc.value)
    assert f"Invalid inputs for content_type '{content_type}': {removed}." in message
    assert "Allowed inputs: content, description, header_path" in message


@pytest.mark.parametrize("content_type", ["figure", "tables", "picture", "formula"])
def test_content_rejects_unknown_item_type(content_type: str) -> None:
    with pytest.raises(ValidationError):
        Content(
            content_type=content_type,  # type: ignore[arg-type]
            inputs=["content"],
            vectors=[_dense()],
        )


@pytest.mark.parametrize(
    "name",
    ["id", "content", "header_path", "file_name", "pages", "document_id", "token_count",
     "chunk_index"],
)
def test_embedding_vector_rejects_chunk_record_field_names(name: str) -> None:
    """``chunk_index`` is refused by the ``chunk_`` prefix rule first, as on the backend."""
    with pytest.raises(ValidationError, match="reserved"):
        _dense(name)


@pytest.mark.parametrize("name", ["text_dense", "content_dense", "ids", "page"])
def test_embedding_vector_accepts_names_near_chunk_fields(name: str) -> None:
    assert _dense(name).field_name == name
