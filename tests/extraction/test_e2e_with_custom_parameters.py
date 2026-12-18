"""Live: explicit client timeout and polling parameters, and per-call overrides."""

import os

import pytest

from neurolinker_sdk import AsyncNeuroLinker, ContentType


@pytest.mark.asyncio
async def test_e2e_with_explicit_client_parameters(live_extraction) -> None:
    async with AsyncNeuroLinker(
        token=os.environ["NEUROLINKER_API_KEY"],
        timeout_s=900.0,
        poll_interval_s=1.0,
        poll_max_interval_s=6.0,
    ) as client:
        # Per-call polling overrides.
        status_resp = await client.extraction.wait_for_request(
            live_extraction.request_uid,
            timeout_s=600.0,
            poll_interval_s=1.5,
            poll_max_interval_s=8.0,
        )
        document_ids = client.extraction.extract_document_ids(status_resp)
        assert document_ids, f"No document IDs found in status response: {status_resp}"

        markdown = await client.extraction.documents.markdown(
            document_ids,
            content_types=[ContentType.TEXT],
        )
        assert markdown.get("success") is True
        assert isinstance(markdown.get("results"), list)
