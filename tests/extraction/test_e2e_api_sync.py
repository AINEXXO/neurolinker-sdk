"""Live: every read endpoint of a completed extraction, through the sync client."""

from neurolinker_sdk import NeuroLinker


def _assert_documents_results_schema(payload: dict) -> None:
    assert isinstance(payload, dict)
    assert "success" in payload
    assert "results" in payload
    assert isinstance(payload["results"], list)


def test_e2e_all_public_endpoints_sync(live_extraction) -> None:
    doc_ids = list(live_extraction.document_ids)

    with NeuroLinker.from_env() as client:
        tasks = client.extraction.list_tasks()
        assert isinstance(tasks, dict)
        assert "success" in tasks

        status = client.extraction.status.request(live_extraction.request_uid)
        assert status.get("status") == "completed", status

        doc_status = client.extraction.status.document(doc_ids[0])
        assert isinstance(doc_status, dict)
        assert "success" in doc_status

        _assert_documents_results_schema(client.extraction.documents.json(doc_ids))
        _assert_documents_results_schema(client.extraction.documents.markdown(doc_ids))
        _assert_documents_results_schema(
            client.extraction.documents.document_summary(doc_ids, summary_type="page")
        )
        _assert_documents_results_schema(client.extraction.documents.page_summaries(doc_ids))
        _assert_documents_results_schema(client.extraction.documents.images(doc_ids))
