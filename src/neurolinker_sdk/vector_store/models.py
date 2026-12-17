from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..errors import NeuroLinkerConfigError

# Abstract dtypes accepted by the backend collection schema. The concrete
# provider (Milvus/Qdrant/Pinecone) translates these to native types.
# Scalar dtypes: ``date`` is an ISO ``YYYY-MM-DD`` string, ``array`` a list of
# text, ``number_array`` a list of numbers.
ScalarDType = Literal[
    "text",
    "int",
    "float",
    "bool",
    "date",
    "array",
    "number_array",
    "json",
]
DType = Literal[
    "text",
    "int",
    "float",
    "bool",
    "date",
    "array",
    "number_array",
    "json",
    "dense_vector",
    "sparse_vector",
]

Distance = Literal["cosine", "dot", "euclidean"]
Provider = Literal["milvus", "qdrant", "pinecone"]

# Record keys that were removed in RAG schema v2, with what to map instead.
_REMOVED_RECORD_SOURCES = {
    "item_content": "'item_content' was removed: map 'chunk_content', the text an LLM reads.",
    "item_token_count": "'item_token_count' was removed: map 'chunk_token_count'.",
    "embedding_items.content": (
        "'embedding_items.content' was removed: map 'content', the text an LLM reads."
    ),
    "embedding_items.token_count": (
        "'embedding_items.token_count' was removed: map 'token_count'."
    ),
}


class FieldDef(BaseModel):
    """A field in a vector-store collection.

    Uses abstract dtypes that the target provider translates to its
    native types. Use ``options`` for provider-specific per-field
    settings (e.g. Milvus's ``max_length`` or ``enable_analyzer``);
    see the README for the keys each provider accepts.

    ``nullable`` lets records leave a scalar field empty (for example a
    document metadata value the document does not have). Only non-primary
    scalar fields can be nullable. Milvus enforces it; schemaless providers
    ignore it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    dtype: DType
    dim: Optional[int] = Field(default=None, ge=1)
    distance: Optional[Distance] = None
    is_primary: bool = False
    nullable: bool = False
    options: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name_non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("Field name cannot be empty")
        return v

    @model_validator(mode="after")
    def _dense_vector_requires_dim(self) -> Self:
        if self.distance is not None and self.dtype != "dense_vector":
            raise ValueError(
                f"Field '{self.name}': distance is only valid for dense_vector fields"
            )
        if self.dtype == "dense_vector" and (self.dim is None or self.dim <= 0):
            raise ValueError(
                f"Field '{self.name}': dense_vector requires dim > 0"
            )
        if self.dtype == "dense_vector" and self.distance is None:
            self.distance = "cosine"
        if self.nullable and (self.dtype in ("dense_vector", "sparse_vector") or self.is_primary):
            raise ValueError(
                f"Field '{self.name}': only non-primary scalar fields can be nullable"
            )
        return self


class CollectionSchema(BaseModel):
    """Definition of a vector-store collection.

    Use ``options`` for collection-wide provider settings such as
    Pinecone serverless ``cloud`` and ``region``. Per-field settings
    belong on :class:`FieldDef.options` instead. See the README for
    the keys each provider accepts.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    fields: List[FieldDef] = Field(min_length=1)
    description: str = ""
    options: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _name_non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("Collection name cannot be empty")
        return v

    @model_validator(mode="after")
    def _validate_fields(self) -> Self:
        names = [f.name for f in self.fields]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate field names in collection")
        primary_keys = [f for f in self.fields if f.is_primary]
        if len(primary_keys) > 1:
            raise ValueError("Collection can have at most one primary key field")
        return self


class VectorDBConfig(BaseModel):
    """Vector database connection configuration.

    ``uri`` is the cluster endpoint and ``api_key`` its connection token.
    ``provider`` (``"milvus"``, ``"qdrant"`` or ``"pinecone"``) names the
    database; omit it to let the backend detect it from ``uri``. ``namespace`` is
    the Milvus database or the Pinecone namespace (Qdrant: leave it empty). The
    ``database`` argument of ``collections.create`` and ``jobs.create`` is its
    older name; give at most one of them.
    """

    model_config = ConfigDict(extra="forbid")

    uri: str
    api_key: Optional[str] = None
    provider: Optional[Provider] = None
    namespace: Optional[str] = None
    timeout: int = 300

    @field_validator("uri")
    @classmethod
    def _uri_non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("uri cannot be empty")
        return v


class FieldMapping(BaseModel):
    """Mapping from a key of the vector-store record to a collection field.

    The backend writes one record per embedding item. ``source`` names one of
    its keys:

    * ``item_*``: the matched item (``item_id``, ``item_type``,
      ``item_description``, ``item_url``).
    * ``chunk_*``: its chunk (``chunk_id``, ``chunk_document_id``,
      ``chunk_file_name``, ``chunk_index``, ``chunk_token_count``,
      ``chunk_header_path``, ``chunk_pages``, ``chunk_content``).
    * ``meta_<field>``: the document's metadata fields, from the markdown field
      extraction run named by the chunking job's ``metadata_request_uid``.
    * ``<vector name>``: a vector, by the ``field_name`` chosen in the
      embedding request (e.g. ``text_dense``). This is the coupling point with
      Embedding.

    The backend also accepts the dotted paths of the chunk files
    (``embedding_items.id``, ``content``, ``header_path``,
    ``embedding_items.vectors.text_dense``, ``metadata.<field>``).
    ``item_content`` and ``item_token_count`` were removed (map
    ``chunk_content`` / ``chunk_token_count``) and are rejected.

    ``dtype`` (optional) is the dtype of the target field. A scalar dtype makes
    the backend convert every value to it the same way for every provider
    (dates to ``YYYY-MM-DD``, arrays to a list of text, ...); a value that
    cannot be converted is stored as an empty field. Omit it to load values as
    they are.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    source: str
    dtype: Optional[DType] = None

    @field_validator("name", "source")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("must be a non-empty string")
        return v

    @field_validator("source")
    @classmethod
    def _source_not_removed(cls, v: str) -> str:
        """Refuse a record key that RAG schema v2 removed, naming what to map instead."""
        if v in _REMOVED_RECORD_SOURCES:
            raise ValueError(_REMOVED_RECORD_SOURCES[v])
        return v


def resolve_namespace(vector_db_config: Dict[str, Any], database: Optional[str]) -> Dict[str, Any]:
    """Merge the older ``database`` argument into ``vector_db_config["namespace"]``.

    Args:
        vector_db_config: A validated, dumped :class:`VectorDBConfig`.
        database: The ``database`` argument of the call (``""`` when not given).

    Returns:
        A copy of ``vector_db_config`` whose ``namespace`` is the one given, or
        absent when neither was given.

    Raises:
        NeuroLinkerConfigError: Both are given with different values.
    """
    namespace = vector_db_config.get("namespace") or ""
    legacy = database or ""
    if namespace and legacy and namespace != legacy:
        raise NeuroLinkerConfigError(
            f"Give the database once: vector_db_config.namespace is '{namespace}' "
            f"but database is '{legacy}'."
        )
    out = {k: v for k, v in vector_db_config.items() if k != "namespace"}
    if namespace or legacy:
        out["namespace"] = namespace or legacy
    return out


def vector_db_config_payload(vector_db_config: Dict[str, Any]) -> Dict[str, Any]:
    """The backend's ``vector_db_config`` wire shape: ``uri`` is sent as ``endpoint``."""
    out: Dict[str, Any] = {
        "endpoint": vector_db_config["uri"],
        "timeout": vector_db_config.get("timeout", 300),
    }
    for key in ("provider", "api_key"):
        if vector_db_config.get(key) is not None:
            out[key] = vector_db_config[key]
    if vector_db_config.get("namespace"):
        out["namespace"] = vector_db_config["namespace"]
    return out


def field_mapping_payload(mapping: Dict[str, Any]) -> Dict[str, Any]:
    """The backend's field mapping wire shape: ``destination_field`` / ``source_field``."""
    out: Dict[str, Any] = {
        "destination_field": mapping["name"],
        "source_field": mapping["source"],
    }
    if mapping.get("dtype") is not None:
        out["dtype"] = mapping["dtype"]
    return out
