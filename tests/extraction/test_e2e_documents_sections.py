"""Live: the page, section and document summary endpoints."""

import pytest
from test_e2e_api_sync import _assert_documents_results_schema

from neurolinker_sdk import AsyncNeuroLinker


@pytest.mark.asyncio
async def test_documents_summary_endpoints(live_extraction) -> None:
    doc_ids = list(live_extraction.document_ids)
    async with AsyncNeuroLinker.from_env() as client:
        documents = client.extraction.documents
        _assert_documents_results_schema(await documents.page_summaries(doc_ids))
        # document-summary requires summary_type.
        _assert_documents_results_schema(
            await documents.document_summary(doc_ids, summary_type="page")
        )
        _assert_documents_results_schema(await documents.section_summaries(doc_ids))
        _assert_documents_results_schema(
            await documents.document_summary(doc_ids, summary_type="section")
        )
