"""Live: every read endpoint of a completed extraction, through the async client."""

import pytest
from test_e2e_api_sync import _assert_documents_results_schema

from neurolinker_sdk import AsyncNeuroLinker


@pytest.mark.asyncio
async def test_e2e_all_public_endpoints_async(live_extraction) -> None:
    doc_ids = list(live_extraction.document_ids)

    async with AsyncNeuroLinker.from_env() as client:
        tasks = await client.extraction.list_tasks()
        assert isinstance(tasks, dict)
        assert "success" in tasks

        status = await client.extraction.status.request(live_extraction.request_uid)
        assert status.get("status") == "completed", status

        doc_status = await client.extraction.status.document(doc_ids[0])
        assert isinstance(doc_status, dict)
        assert "success" in doc_status

        _assert_documents_results_schema(await client.extraction.documents.json(doc_ids))
        _assert_documents_results_schema(await client.extraction.documents.markdown(doc_ids))
        _assert_documents_results_schema(
            await client.extraction.documents.document_summary(doc_ids, summary_type="page")
        )
        _assert_documents_results_schema(await client.extraction.documents.page_summaries(doc_ids))
        _assert_documents_results_schema(await client.extraction.documents.images(doc_ids))
