from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple, get_args

import httpx

from ..errors import NeuroLinkerConfigError
from ..http import (
    _build_url,
    _coerce_files,
    _encode_form_payload,
    _json_headers,
    _raise_for_status,
)


class EnrichmentMode(str, Enum):
    """How Picture/Table content is enriched. ``BASE`` (the only mode) writes a
    description of each table and picture."""

    BASE = "base"


# How a full extraction re-reads its tables and charts: "off" (no re-read),
# "standard" (a large vision model re-reads every page with a table or a chart) or
# "max" (a stronger vision model re-reads each page with a table, whole).
TableRereadMode = Literal["off", "standard", "max"]
_TABLE_REREAD_MODES: Tuple[str, ...] = get_args(TableRereadMode)


def _normalize_enrichment_mode(enrichment_mode: EnrichmentMode | str | None) -> str | None:
    if enrichment_mode is None:
        return None
    if enrichment_mode == "turbo":
        raise NeuroLinkerConfigError(
            "enrichment_mode 'turbo' was removed; use 'base' (the only mode) or omit it."
        )
    try:
        return EnrichmentMode(enrichment_mode).value
    except ValueError as exc:
        valid = tuple(mode.value for mode in EnrichmentMode)
        raise NeuroLinkerConfigError(
            f"enrichment_mode must be one of {valid}, got {enrichment_mode!r}."
        ) from exc


def _validate_table_reread(
    table_reread: Optional[bool], table_reread_mode: Optional[TableRereadMode] = None
) -> None:
    """Reject a ``table_reread`` / ``table_reread_mode`` pair the backend would refuse.

    Raises:
        NeuroLinkerConfigError: ``table_reread`` is not a bool, ``table_reread_mode`` is not
            one of ``"off"``, ``"standard"``, ``"max"``, or ``table_reread`` is ``False``
            with a mode other than ``"off"``.
    """
    if table_reread is not None and not isinstance(table_reread, bool):
        raise NeuroLinkerConfigError(
            f"table_reread must be a bool or None, got {table_reread!r}."
        )
    if table_reread_mode is None:
        return
    if not isinstance(table_reread_mode, str) or table_reread_mode not in _TABLE_REREAD_MODES:
        raise NeuroLinkerConfigError(
            f"table_reread_mode must be one of {_TABLE_REREAD_MODES} or None, "
            f"got {table_reread_mode!r}."
        )
    if table_reread is False and table_reread_mode != "off":
        raise NeuroLinkerConfigError(
            f"table_reread=False cannot be combined with table_reread_mode="
            f"{table_reread_mode!r}: pass table_reread_mode='off' or leave table_reread unset."
        )


def _validate_submit_modes(
    *, has_docs: bool, has_urls: bool, method_label: str
) -> None:
    if has_docs and has_urls:
        raise NeuroLinkerConfigError(
            f"Invalid {method_label} call: provide either 'documents' or 'urls', not both."
        )
    if not has_docs and not has_urls:
        raise NeuroLinkerConfigError(
            f"Invalid {method_label} call: you must provide either 'documents' or 'urls'."
        )


def _validate_json_schema(json_schema: Any) -> None:
    if not isinstance(json_schema, dict):
        raise NeuroLinkerConfigError(
            "json_schema must be a dict conforming to JSON Schema Draft 7 "
            "(supported subset). Got: " + type(json_schema).__name__
        )
    if not json_schema:
        raise NeuroLinkerConfigError("json_schema cannot be empty.")


# Namespaces of a vector-store record. A markdown field extraction's fields
# reach each chunk record as ``meta_<field>``, so a top-level field may not
# start with one of them (checked case-insensitively, as the backend does).
_RECORD_PREFIXES = ("item_", "chunk_", "meta_")


def _validate_metadata_field_names(json_schema: Dict[str, Any]) -> None:
    """Reject top-level schema properties that use a record namespace.

    Raises:
        NeuroLinkerConfigError: A top-level property name starts with ``item_``,
            ``chunk_`` or ``meta_`` (any case). Nested properties are not checked:
            they never become record fields.
    """
    properties = json_schema.get("properties")
    if not isinstance(properties, dict):
        return
    for key in properties:
        prefix = next((p for p in _RECORD_PREFIXES if str(key).lower().startswith(p)), None)
        if prefix:
            raise NeuroLinkerConfigError(
                f"$.properties.{key}: names starting with '{prefix}' are reserved for the "
                "fields Neurolinker adds to each chunk record. Rename the field."
            )


def _markdown_targets_payload(
    document_ids: Optional[List[str]], bucket_uid: Optional[str]
) -> Dict[str, Any]:
    """Return the target part of an extract-fields-from-markdown body.

    Exactly one of ``document_ids`` (non-empty list) and ``bucket_uid``
    (non-empty string) must be given, as the backend requires.
    """
    if document_ids is not None and bucket_uid is not None:
        raise NeuroLinkerConfigError(
            "Invalid extract_fields_from_markdown call: provide either 'document_ids' "
            "or 'bucket_uid', not both."
        )
    if document_ids is None and bucket_uid is None:
        raise NeuroLinkerConfigError(
            "Invalid extract_fields_from_markdown call: you must provide either "
            "'document_ids' or 'bucket_uid'."
        )
    if document_ids is not None:
        if not isinstance(document_ids, list) or not document_ids:
            raise NeuroLinkerConfigError("document_ids must be a non-empty list.")
        return {"document_ids": document_ids}
    if not isinstance(bucket_uid, str) or not bucket_uid:
        raise NeuroLinkerConfigError("bucket_uid must be a non-empty string.")
    return {"bucket_uid": bucket_uid}


class ExtractResource:
    def __init__(self, base_url: str, token: str, client: httpx.Client):
        self._base_url = base_url
        self._token = token
        self._client = client

    def extract(
        self,
        *,
        documents: Optional[List[Tuple[str, bytes]]] = None,
        urls: Optional[List[str]] = None,
        alias: Optional[str] = None,
        description: Optional[str] = None,
        enrichment_mode: EnrichmentMode | str | None = None,
        table_reread: Optional[bool] = None,
        table_reread_mode: Optional[TableRereadMode] = None,
    ) -> Dict[str, Any]:
        """
        POST /v1/extract

        Contract (per documentation):
          - If uploading files via 'documents', then 'form' must be an empty JSON object: {}
            (or carry optional keys like ``enrichment_mode``).
          - If providing URLs in 'form', then 'documents' must be an empty list: [].

        ``enrichment_mode`` selects how Picture/Table content is enriched. The only
        mode is ``"base"``: a description of each table and picture. Omit (``None``)
        to use the backend default (``"base"``).

        ``table_reread`` re-reads every page that has a table or a chart with a large
        vision model and keeps its reading of those tables and chart data: more
        accurate and slower. ``False`` keeps the layout model's
        reading. Omit (``None``) to use the backend default (``True``).

        ``table_reread_mode`` picks how the tables and charts are re-read:

        - ``"off"``: no re-read; the layout model's reading is kept.
        - ``"standard"``: a large vision model re-reads every page that has a table
          or a chart (what ``table_reread=True`` runs).
        - ``"max"``: a stronger vision model re-reads each page that has a table,
          the whole page; the standard model covers what it leaves unread or when it
          fails, and pages with only charts stay on the standard model. Best for
          dense or complex tables (merged cells, multi-level headers, long numeric
          grids). It can take longer and may be billed differently from ``"standard"``.

        Omit (``None``) to let ``table_reread`` decide (``"standard"`` when it is
        ``True`` or unset, ``"off"`` when it is ``False``). ``table_reread=False``
        with a mode other than ``"off"`` raises :class:`NeuroLinkerConfigError`.

        This method enforces the contract by:
          - Rejecting mixed usage (documents + urls)
          - Building the form JSON consistently across both modes
        """
        has_docs = bool(documents)
        has_urls = bool(urls)
        _validate_submit_modes(has_docs=has_docs, has_urls=has_urls, method_label="extract")
        enrichment_mode_value = _normalize_enrichment_mode(enrichment_mode)
        _validate_table_reread(table_reread, table_reread_mode)

        url = _build_url(self._base_url, "/v1/extract")
        headers = _json_headers(self._token)

        form_json = _encode_form_payload(
            urls=urls if has_urls else None,
            alias=alias,
            description=description,
            enrichment_mode=enrichment_mode_value,
            table_reread=table_reread,
            table_reread_mode=table_reread_mode,
        )
        data = {"form": form_json}

        if has_docs:
            files = _coerce_files(documents)
            resp = self._client.post(url, headers=headers, data=data, files=files)
        else:
            resp = self._client.post(url, headers=headers, data=data, files=[])

        _raise_for_status(resp)
        return resp.json()

    def extract_fields(
        self,
        *,
        json_schema: Dict[str, Any],
        documents: Optional[List[Tuple[str, bytes]]] = None,
        urls: Optional[List[str]] = None,
        alias: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        POST /v1/extract-fields

        Submits PDFs plus a JSON Schema (Draft 7, supported subset) and returns
        a payload conforming to the schema for each document. Same
        documents-or-urls contract as :meth:`extract`.
        """
        has_docs = bool(documents)
        has_urls = bool(urls)
        _validate_submit_modes(has_docs=has_docs, has_urls=has_urls, method_label="extract_fields")
        _validate_json_schema(json_schema)

        url = _build_url(self._base_url, "/v1/extract-fields")
        headers = _json_headers(self._token)

        form_json = _encode_form_payload(
            urls=urls if has_urls else None,
            alias=alias,
            description=description,
            json_schema=json_schema,
        )
        data = {"form": form_json}

        if has_docs:
            files = _coerce_files(documents)
            resp = self._client.post(url, headers=headers, data=data, files=files)
        else:
            resp = self._client.post(url, headers=headers, data=data, files=[])

        _raise_for_status(resp)
        return resp.json()

    def extract_fields_from_markdown(
        self,
        *,
        json_schema: Dict[str, Any],
        document_ids: Optional[List[str]] = None,
        bucket_uid: Optional[str] = None,
        alias: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        POST /v1/extract-fields-from-markdown

        Extracts scalar fields from the markdown of already full-extracted
        documents (no upload). Name the documents with exactly one of:

        - ``document_ids``: the ``document_uid`` values of completed
          full-extraction documents;
        - ``bucket_uid``: every document of a bucket (a source without
          ``doc_uids`` contributes every full-extraction document of its request).

        The response carries a
        ``document_map`` mapping each source ``document_uid`` to a new one — use
        the new ids for polling (``status.request`` / ``wait_for_request``) and
        retrieval (``documents.scalars``). See
        :func:`neurolinker_sdk.extract_markdown_document_ids`. Source documents
        rejected at submit (not a completed full extraction, not owned, …) are
        listed in the response's ``skipped``.

        The fields become each chunk's ``metadata`` when the run is named by a
        chunking job's ``metadata_request_uid``, and reach the vector store as
        ``meta_<field>``. So a top-level field name may not start with ``item_``,
        ``chunk_`` or ``meta_`` (any case): such a schema raises
        :class:`NeuroLinkerConfigError` before the call.
        """
        targets = _markdown_targets_payload(document_ids, bucket_uid)
        _validate_json_schema(json_schema)
        _validate_metadata_field_names(json_schema)

        url = _build_url(self._base_url, "/v1/extract-fields-from-markdown")
        payload: Dict[str, Any] = {**targets, "json_schema": json_schema}
        if alias:
            payload["alias"] = alias
        if description:
            payload["description"] = description

        resp = self._client.post(url, json=payload, headers=_json_headers(self._token))
        _raise_for_status(resp)
        return resp.json()

    def generate_schema(self, *, description: str) -> Dict[str, Any]:
        """
        POST /v1/generate-schema

        Generates a JSON Schema from a natural-language description. Synchronous
        endpoint (no async pipeline, no credits). The returned schema already
        conforms to the supported subset expected by :meth:`extract_fields`.
        """
        if not description or not description.strip():
            raise NeuroLinkerConfigError("description must be a non-empty string.")

        url = _build_url(self._base_url, "/v1/generate-schema")
        resp = self._client.post(
            url,
            json={"description": description},
            headers=_json_headers(self._token),
        )
        _raise_for_status(resp)
        return resp.json()


class AsyncExtractResource:
    def __init__(self, base_url: str, token: str, client: httpx.AsyncClient):
        self._base_url = base_url
        self._token = token
        self._client = client

    async def extract(
        self,
        *,
        documents: Optional[List[Tuple[str, bytes]]] = None,
        urls: Optional[List[str]] = None,
        alias: Optional[str] = None,
        description: Optional[str] = None,
        enrichment_mode: EnrichmentMode | str | None = None,
        table_reread: Optional[bool] = None,
        table_reread_mode: Optional[TableRereadMode] = None,
    ) -> Dict[str, Any]:
        """
        Async version of ExtractResource.extract().
        Enforces the same request contract described in the sync method.
        ``enrichment_mode`` is ``"base"`` (a description of each table and picture),
        the only mode.
        ``table_reread`` toggles the table and chart re-read (backend default ``True``).
        ``table_reread_mode`` picks ``"off"``, ``"standard"`` or ``"max"`` (see the sync
        method); omit it to let ``table_reread`` decide.
        """
        has_docs = bool(documents)
        has_urls = bool(urls)
        _validate_submit_modes(has_docs=has_docs, has_urls=has_urls, method_label="extract")
        enrichment_mode_value = _normalize_enrichment_mode(enrichment_mode)
        _validate_table_reread(table_reread, table_reread_mode)

        url = _build_url(self._base_url, "/v1/extract")
        headers = _json_headers(self._token)

        form_json = _encode_form_payload(
            urls=urls if has_urls else None,
            alias=alias,
            description=description,
            enrichment_mode=enrichment_mode_value,
            table_reread=table_reread,
            table_reread_mode=table_reread_mode,
        )
        data = {"form": form_json}

        if has_docs:
            files = _coerce_files(documents)
            resp = await self._client.post(url, headers=headers, data=data, files=files)
        else:
            resp = await self._client.post(url, headers=headers, data=data, files=[])

        _raise_for_status(resp)
        return resp.json()

    async def extract_fields(
        self,
        *,
        json_schema: Dict[str, Any],
        documents: Optional[List[Tuple[str, bytes]]] = None,
        urls: Optional[List[str]] = None,
        alias: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        has_docs = bool(documents)
        has_urls = bool(urls)
        _validate_submit_modes(has_docs=has_docs, has_urls=has_urls, method_label="extract_fields")
        _validate_json_schema(json_schema)

        url = _build_url(self._base_url, "/v1/extract-fields")
        headers = _json_headers(self._token)

        form_json = _encode_form_payload(
            urls=urls if has_urls else None,
            alias=alias,
            description=description,
            json_schema=json_schema,
        )
        data = {"form": form_json}

        if has_docs:
            files = _coerce_files(documents)
            resp = await self._client.post(url, headers=headers, data=data, files=files)
        else:
            resp = await self._client.post(url, headers=headers, data=data, files=[])

        _raise_for_status(resp)
        return resp.json()

    async def extract_fields_from_markdown(
        self,
        *,
        json_schema: Dict[str, Any],
        document_ids: Optional[List[str]] = None,
        bucket_uid: Optional[str] = None,
        alias: Optional[str] = None,
        description: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Async version of :meth:`ExtractResource.extract_fields_from_markdown`."""
        targets = _markdown_targets_payload(document_ids, bucket_uid)
        _validate_json_schema(json_schema)
        _validate_metadata_field_names(json_schema)

        url = _build_url(self._base_url, "/v1/extract-fields-from-markdown")
        payload: Dict[str, Any] = {**targets, "json_schema": json_schema}
        if alias:
            payload["alias"] = alias
        if description:
            payload["description"] = description

        resp = await self._client.post(url, json=payload, headers=_json_headers(self._token))
        _raise_for_status(resp)
        return resp.json()

    async def generate_schema(self, *, description: str) -> Dict[str, Any]:
        if not description or not description.strip():
            raise NeuroLinkerConfigError("description must be a non-empty string.")

        url = _build_url(self._base_url, "/v1/generate-schema")
        resp = await self._client.post(
            url,
            json={"description": description},
            headers=_json_headers(self._token),
        )
        _raise_for_status(resp)
        return resp.json()
