"""E2E (live API): full extraction with ``table_reread=False``, then markdown
field extraction over a whole bucket, then removing the document from the
bucket. Skipped unless the env vars below are set."""

from __future__ import annotations

import os
import uuid

import pytest

from neurolinker_sdk import (
    NeuroLinker,
    extract_document_ids,
    extract_markdown_document_ids,
    extract_request_uid,
)

TOKEN = os.getenv("NEUROLINKER_API_KEY")
PDF_URL = os.getenv("NEUROLINKER_TEST_PDF_URL")

pytestmark = pytest.mark.skipif(
    not (TOKEN and PDF_URL),
    reason="Set NEUROLINKER_API_KEY and NEUROLINKER_TEST_PDF_URL to run this E2E test.",
)

SCHEMA = {
    "type": "object",
    "properties": {"title": {"type": "string", "description": "Document title"}},
}


def test_e2e_markdown_fields_by_bucket_and_remove_document_sync() -> None:
    bucket_uid = None

    with NeuroLinker.from_env() as client:
        try:
            submit = client.extraction.extract(
                urls=[PDF_URL], alias="sdk-e2e-md-bucket", table_reread=False
            )
            request_uid = extract_request_uid(submit)
            final = client.extraction.wait_for_request(request_uid)
            assert final.get("status") == "completed", f"Extraction did not complete: {final}"
            doc_uids = extract_document_ids(final)
            assert doc_uids

            created = client.management.buckets.create(
                name=f"sdk-e2e-md-bucket-{uuid.uuid4().hex[:8]}"
            )
            bucket_uid = created["bucket_uid"]
            # A whole-request source (no doc_uids): the bucket resolves every
            # full-extraction document of the request.
            client.management.buckets.add_sources(
                bucket_uid, sources=[{"request_uid": request_uid}]
            )

            md_submit = client.extraction.extract_fields_from_markdown(
                json_schema=SCHEMA, bucket_uid=bucket_uid
            )
            sources = {m["source_document_uid"] for m in md_submit.get("document_map", [])}
            assert sources == set(doc_uids), f"Unexpected document_map: {md_submit}"
            new_ids = extract_markdown_document_ids(md_submit)

            md_final = client.extraction.wait_for_request(extract_request_uid(md_submit))
            assert md_final.get("status") in ("completed", "partial", "failed")
            scalars = client.extraction.documents.scalars(new_ids)
            assert isinstance(scalars.get("results"), list)

            # Remove every document: the whole-request source is expanded, then
            # dropped once empty.
            for doc_uid in doc_uids:
                client.management.buckets.remove_document(
                    bucket_uid, request_uid=request_uid, doc_uid=doc_uid
                )
            assert client.management.buckets.get(bucket_uid).get("sources") == []
        finally:
            if bucket_uid:
                client.management.buckets.delete(bucket_uid)
