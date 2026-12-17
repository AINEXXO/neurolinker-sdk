"""Live: the minimal async SDK flow with the client helpers.

The shared ``live_extraction`` fixture already submits through these helpers
with the sync client; this test runs the async helpers on that request.
"""

import pytest

from neurolinker_sdk import AsyncNeuroLinker


@pytest.mark.asyncio
async def test_e2e_minimal_sdk_usage(live_extraction) -> None:
    async with AsyncNeuroLinker.from_env() as client:
        status_resp = await client.extraction.wait_for_request(live_extraction.request_uid)
        document_ids = client.extraction.extract_document_ids(status_resp)
        assert sorted(document_ids) == sorted(live_extraction.document_ids), status_resp

        docs_json = await client.extraction.documents.json(document_ids)
        assert isinstance(docs_json, dict)
        assert docs_json.get("success") is True
        assert isinstance(docs_json.get("results"), list)
