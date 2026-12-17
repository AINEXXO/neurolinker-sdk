"""Live: the content_types filter on the markdown and JSON endpoints.

Verifies that the backend accepts each content class and returns a valid
DocumentResultResponse for it.
"""

import pytest
from test_e2e_api_sync import _assert_documents_results_schema

from neurolinker_sdk import AsyncNeuroLinker, ContentType, NeuroLinker

CONTENT_TYPES = (ContentType.TEXT, ContentType.FORMULA, ContentType.TABLES, ContentType.IMAGES)


@pytest.mark.asyncio
async def test_documents_content_types_async(live_extraction) -> None:
    doc_ids = list(live_extraction.document_ids)
    async with AsyncNeuroLinker.from_env() as client:
        for ct in CONTENT_TYPES:
            md = await client.extraction.documents.markdown(doc_ids, content_types=[ct])
            _assert_documents_results_schema(md)
            js = await client.extraction.documents.json(doc_ids, content_types=[ct])
            _assert_documents_results_schema(js)


def test_documents_content_types_sync(live_extraction) -> None:
    doc_ids = list(live_extraction.document_ids)
    with NeuroLinker.from_env() as client:
        for ct in CONTENT_TYPES:
            md = client.extraction.documents.markdown(doc_ids, content_types=[ct])
            _assert_documents_results_schema(md)
            js = client.extraction.documents.json(doc_ids, content_types=[ct])
            _assert_documents_results_schema(js)
