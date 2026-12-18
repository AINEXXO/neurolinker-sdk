"""Live: a client built from a token alone, without from_env().

base_url is resolved automatically to the default deployment URL.
"""

import os

import pytest

from neurolinker_sdk import AsyncNeuroLinker


@pytest.mark.asyncio
async def test_e2e_without_from_env(live_extraction) -> None:
    async with AsyncNeuroLinker(token=os.environ["NEUROLINKER_API_KEY"]) as client:
        status_resp = await client.extraction.wait_for_request(live_extraction.request_uid)
        document_ids = client.extraction.extract_document_ids(status_resp)
        assert document_ids, f"No document IDs found in status response: {status_resp}"

        result = await client.extraction.documents.document_summary(
            document_ids, summary_type="page"
        )
        assert result.get("success") is True
        assert isinstance(result.get("results"), list)
