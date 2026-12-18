"""Live: the make-zip endpoint, for a whole job and for one document."""

import pytest

from neurolinker_sdk import AsyncNeuroLinker, NeuroLinker


def _assert_zip_url(payload: dict) -> None:
    assert isinstance(payload, dict)
    assert payload.get("success") is True
    assert isinstance(payload.get("url"), str)
    assert payload["url"].startswith("http")


@pytest.mark.asyncio
async def test_make_zip_async(live_extraction) -> None:
    async with AsyncNeuroLinker.from_env() as client:
        job_zip = await client.extraction.make_zip(
            job_uid=live_extraction.request_uid,
            local_images=True,
        )
        _assert_zip_url(job_zip)
        print(f"[ASYNC] Job ZIP URL: {job_zip['url']}")

        doc_zip = await client.extraction.make_zip(
            job_uid=live_extraction.request_uid,
            document_uid=live_extraction.document_ids[0],
            content_types=["text"],
        )
        _assert_zip_url(doc_zip)
        print(f"[ASYNC] Document ZIP URL: {doc_zip['url']}")


def test_make_zip_sync(live_extraction) -> None:
    with NeuroLinker.from_env() as client:
        # Filter the JSON and Markdown output by content type.
        job_zip = client.extraction.make_zip(
            job_uid=live_extraction.request_uid,
            content_types=["text"],
        )
        _assert_zip_url(job_zip)
        print(f"[SYNC] Job ZIP URL: {job_zip['url']}")

        doc_zip = client.extraction.make_zip(
            job_uid=live_extraction.request_uid,
            document_uid=live_extraction.document_ids[0],
            content_types=["text"],
        )
        _assert_zip_url(doc_zip)
        print(f"[SYNC] Document ZIP URL: {doc_zip['url']}")
