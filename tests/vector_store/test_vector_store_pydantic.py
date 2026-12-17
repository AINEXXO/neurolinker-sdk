from __future__ import annotations

import pytest
from pydantic import ValidationError

from neurolinker_sdk.vector_store import (
    CollectionSchema,
    FieldDef,
    FieldMapping,
    VectorDBConfig,
)

# ---------------------------------------------------------------------------
# FieldDef — dtype enum + dense_vector dim requirement
# ---------------------------------------------------------------------------


def test_field_def_accepts_all_abstract_dtypes() -> None:
    FieldDef(name="a", dtype="text")
    FieldDef(name="b", dtype="int")
    FieldDef(name="c", dtype="float")
    FieldDef(name="d", dtype="bool")
    FieldDef(name="e", dtype="json")
    FieldDef(name="f", dtype="date")
    FieldDef(name="g", dtype="array")
    FieldDef(name="h", dtype="number_array")
    FieldDef(name="v", dtype="dense_vector", dim=1024)
    FieldDef(name="s", dtype="sparse_vector")


def test_field_def_nullable_defaults_to_false() -> None:
    assert FieldDef(name="a", dtype="text").nullable is False


@pytest.mark.parametrize("dtype", ["text", "int", "date", "array", "number_array", "json"])
def test_scalar_field_can_be_nullable(dtype: str) -> None:
    field = FieldDef(name="a", dtype=dtype, nullable=True)  # type: ignore[arg-type]
    assert field.model_dump()["nullable"] is True


def test_vector_fields_cannot_be_nullable() -> None:
    with pytest.raises(ValidationError, match="nullable"):
        FieldDef(name="v", dtype="dense_vector", dim=8, nullable=True)
    with pytest.raises(ValidationError, match="nullable"):
        FieldDef(name="s", dtype="sparse_vector", nullable=True)


def test_primary_field_cannot_be_nullable() -> None:
    with pytest.raises(ValidationError, match="nullable"):
        FieldDef(name="id", dtype="text", is_primary=True, nullable=True)


def test_field_def_rejects_unknown_dtype() -> None:
    with pytest.raises(ValidationError):
        FieldDef(name="x", dtype="VARCHAR")  # type: ignore[arg-type]


def test_field_def_rejects_empty_name() -> None:
    with pytest.raises(ValidationError):
        FieldDef(name="", dtype="text")


def test_dense_vector_requires_dim() -> None:
    with pytest.raises(ValidationError):
        FieldDef(name="v", dtype="dense_vector")


def test_dense_vector_rejects_zero_dim() -> None:
    with pytest.raises(ValidationError):
        FieldDef(name="v", dtype="dense_vector", dim=0)


def test_sparse_vector_does_not_require_dim() -> None:
    cfg = FieldDef(name="s", dtype="sparse_vector")
    assert cfg.dim is None


def test_field_def_forbids_unknown_field() -> None:
    with pytest.raises(ValidationError):
        FieldDef.model_validate({
            "name": "x",
            "dtype": "text",
            "bogus": True,
        })


def test_field_def_default_distance_is_cosine() -> None:
    cfg = FieldDef(name="v", dtype="dense_vector", dim=128)
    assert cfg.distance == "cosine"


def test_scalar_field_rejects_distance() -> None:
    with pytest.raises(ValidationError):
        FieldDef(name="x", dtype="text", distance="cosine")


def test_sparse_vector_rejects_distance() -> None:
    with pytest.raises(ValidationError):
        FieldDef(name="s", dtype="sparse_vector", distance="dot")


def test_field_def_accepts_options_dict() -> None:
    cfg = FieldDef(
        name="content",
        dtype="text",
        options={"enable_analyzer": True, "enable_match": True},
    )
    assert cfg.options == {"enable_analyzer": True, "enable_match": True}


# ---------------------------------------------------------------------------
# CollectionSchema
# ---------------------------------------------------------------------------


def test_collection_schema_requires_at_least_one_field() -> None:
    with pytest.raises(ValidationError):
        CollectionSchema(name="c", fields=[])


def test_collection_schema_rejects_empty_name() -> None:
    with pytest.raises(ValidationError):
        CollectionSchema(name="", fields=[FieldDef(name="a", dtype="text")])


def test_collection_schema_rejects_duplicate_field_names() -> None:
    with pytest.raises(ValidationError):
        CollectionSchema(
            name="c",
            fields=[
                FieldDef(name="dup", dtype="text"),
                FieldDef(name="dup", dtype="int"),
            ],
        )


def test_collection_schema_rejects_multiple_primary_keys() -> None:
    with pytest.raises(ValidationError):
        CollectionSchema(
            name="c",
            fields=[
                FieldDef(name="a", dtype="text", is_primary=True),
                FieldDef(name="b", dtype="text", is_primary=True),
            ],
        )


def test_collection_schema_accepts_single_primary_key() -> None:
    cs = CollectionSchema(
        name="c",
        fields=[
            FieldDef(name="id", dtype="text", is_primary=True),
            FieldDef(name="content", dtype="text"),
        ],
    )
    assert len(cs.fields) == 2


# ---------------------------------------------------------------------------
# VectorDBConfig
# ---------------------------------------------------------------------------


def test_vector_db_config_rejects_empty_uri() -> None:
    with pytest.raises(ValidationError):
        VectorDBConfig(uri="")


def test_vector_db_config_api_key_preserved() -> None:
    cfg = VectorDBConfig(
        uri="https://example.zilliz.com",
        api_key="cleartext-vdb-token",
    )
    assert cfg.api_key == "cleartext-vdb-token"


def test_vector_db_config_default_timeout() -> None:
    cfg = VectorDBConfig(uri="https://example.zilliz.com")
    assert cfg.timeout == 300


@pytest.mark.parametrize("provider", ["milvus", "qdrant", "pinecone"])
def test_vector_db_config_accepts_provider(provider: str) -> None:
    cfg = VectorDBConfig(uri="https://example", provider=provider)  # type: ignore[arg-type]
    assert cfg.model_dump(exclude_none=True)["provider"] == provider


def test_vector_db_config_provider_is_omitted_by_default() -> None:
    assert "provider" not in VectorDBConfig(uri="https://example").model_dump(exclude_none=True)


def test_vector_db_config_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError):
        VectorDBConfig(uri="https://example", provider="weaviate")  # type: ignore[arg-type]


def test_vector_db_config_forbids_unknown_field() -> None:
    with pytest.raises(ValidationError):
        VectorDBConfig.model_validate({
            "uri": "https://example",
            "bogus": True,
        })


# ---------------------------------------------------------------------------
# FieldMapping
# ---------------------------------------------------------------------------


def test_field_mapping_requires_both_name_and_source() -> None:
    fm = FieldMapping(name="chunk_id", source="item_id")
    assert fm.name == "chunk_id" and fm.source == "item_id"


def test_field_mapping_rejects_empty_source() -> None:
    with pytest.raises(ValidationError):
        FieldMapping(name="x", source="")


def test_field_mapping_rejects_empty_name() -> None:
    with pytest.raises(ValidationError):
        FieldMapping(name="", source="item_id")


def test_field_mapping_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        FieldMapping.model_validate({
            "name": "x",
            "source": "item_id",
            "max_length": 512,
        })


@pytest.mark.parametrize(
    "dtype", ["text", "int", "float", "bool", "date", "array", "number_array", "json"]
)
def test_field_mapping_accepts_scalar_dtypes(dtype: str) -> None:
    mapping = FieldMapping(name="x", source="meta_x", dtype=dtype)  # type: ignore[arg-type]
    assert mapping.model_dump(exclude_none=True) == {
        "name": "x",
        "source": "meta_x",
        "dtype": dtype,
    }


@pytest.mark.parametrize("dtype", ["dense_vector", "sparse_vector"])
def test_field_mapping_accepts_vector_dtypes(dtype: str) -> None:
    """Backend v2 accepts a vector dtype on a mapping too."""
    mapping = FieldMapping(name="v", source="text_dense", dtype=dtype)  # type: ignore[arg-type]
    assert mapping.model_dump(exclude_none=True)["dtype"] == dtype


@pytest.mark.parametrize("dtype", ["VARCHAR", "vector", "string"])
def test_field_mapping_rejects_unknown_dtype(dtype: str) -> None:
    with pytest.raises(ValidationError):
        FieldMapping(name="x", source="item_id", dtype=dtype)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("source", "instead"),
    [
        ("item_content", "chunk_content"),
        ("item_token_count", "chunk_token_count"),
        ("embedding_items.content", "'content'"),
        ("embedding_items.token_count", "'token_count'"),
    ],
)
def test_field_mapping_rejects_removed_sources(source: str, instead: str) -> None:
    with pytest.raises(ValidationError, match=f"'{source}' was removed: map .*{instead}"):
        FieldMapping(name="x", source=source)


@pytest.mark.parametrize(
    "source",
    [
        "item_id",
        "item_type",
        "item_description",
        "item_url",
        "chunk_content",
        "chunk_document_id",
        "chunk_file_name",
        "chunk_index",
        "chunk_token_count",
        "chunk_header_path",
        "chunk_pages",
        "meta_brand",
        "text_dense",
        "embedding_items.id",
        "embedding_items.vectors.text_dense",
        "metadata.brand",
        "content",
        "header_path",
    ],
)
def test_field_mapping_accepts_v2_record_keys(source: str) -> None:
    assert FieldMapping(name="x", source=source).source == source


def test_field_mapping_dtype_is_omitted_by_default() -> None:
    dumped = FieldMapping(name="x", source="item_id").model_dump(exclude_none=True)
    assert "dtype" not in dumped


# ---------------------------------------------------------------------------
# model_dump — excluded fields
# ---------------------------------------------------------------------------


def test_vector_db_config_dump_excludes_none_api_key() -> None:
    cfg = VectorDBConfig(uri="https://example")
    dumped = cfg.model_dump(exclude_none=True)
    assert "api_key" not in dumped
    assert dumped["uri"] == "https://example"


def test_vector_db_config_dump_includes_api_key_when_provided() -> None:
    cfg = VectorDBConfig(uri="https://example", api_key="k")
    dumped = cfg.model_dump(exclude_none=True)
    assert dumped["api_key"] == "k"
