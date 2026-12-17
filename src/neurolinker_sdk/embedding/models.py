from __future__ import annotations

from typing import Annotated, List, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    field_validator,
    model_validator,
)

# Namespaces of a vector-store record (item, chunk, document metadata): a
# vector's field_name may not start with one of them.
_RESERVED_VECTOR_PREFIXES = ("item_", "chunk_", "meta_")
# Top-level chunk keys a field mapping can name directly; a vector named like
# one would clash with it.
_CHUNK_RECORD_FIELDS = frozenset(
    {"id", "content", "header_path", "file_name", "pages", "document_id", "token_count",
     "chunk_index"}
)
# The item types of a chunk: its prose ("text"), and one item per table, chart
# (a picture whose data was read as a table) or image (any other picture).
ItemType = Literal["text", "table", "chart", "image"]
# Every item type takes the same inputs: the item's content and description,
# and the chunk's heading path. A text item has no description, so that input
# adds nothing to a text vector.
_ITEM_INPUTS = frozenset({"content", "description", "header_path"})


class EmbeddingVector(BaseModel):
    """A dense or sparse vector to compute for an embedding content block.

    Extra keys are allowed and sent as they are: the backend passes them to the
    embedding provider as model parameters (for example ``dimensions`` or
    ``input_type`` on an external LiteLLM model).

    ``batch_size`` is the number of texts sent per provider call. Omit it to use
    the backend default (96).
    """

    model_config = ConfigDict(extra="allow")

    vector_type: Literal["dense", "sparse"]
    field_name: str
    model_name: str
    api_key: str | None = None
    batch_size: Annotated[StrictInt, Field(gt=0)] | None = None

    @field_validator("field_name")
    @classmethod
    def _field_name_not_reserved(cls, v: str) -> str:
        """Refuse a name that collides with a record namespace or a chunk field.

        Raises:
            ValueError: ``v`` starts with ``item_``, ``chunk_`` or ``meta_``, or is a
                top-level chunk field (``id``, ``content``, ``header_path``, ...).
        """
        for reserved in _RESERVED_VECTOR_PREFIXES:
            if v.startswith(reserved):
                raise ValueError(
                    f"field_name cannot start with '{reserved}' - reserved namespace for internal "
                    f"fields. Got: '{v}'"
                )
        if v in _CHUNK_RECORD_FIELDS:
            raise ValueError(
                f"field_name '{v}' is reserved for chunk record fields and cannot be used as a "
                "vector name."
            )
        return v


class Content(BaseModel):
    """An embedding content block: an item type plus the vectors to compute for it.

    ``content_type`` is the item type to embed: ``"text"`` (a chunk's prose),
    ``"table"``, ``"chart"`` (a picture whose data was read as a table) or
    ``"image"`` (any other picture). ``inputs`` are the item fields the vectors
    are computed from, any of ``"content"``, ``"description"`` and
    ``"header_path"``, the same for every type.
    """

    model_config = ConfigDict(extra="forbid")

    content_type: ItemType
    inputs: List[str] = Field(min_length=1)
    vectors: List[EmbeddingVector] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_inputs_for_content_type(self) -> Self:
        invalid = sorted(set(self.inputs) - _ITEM_INPUTS)
        if invalid:
            invalid_list = ", ".join(invalid)
            allowed_list = ", ".join(sorted(_ITEM_INPUTS))
            raise ValueError(
                f"Invalid inputs for content_type '{self.content_type}': {invalid_list}. "
                f"Allowed inputs: {allowed_list}"
            )
        return self


