import httpx
import pytest

from neurolinker_sdk import NeuroLinker, extract_document_ids, extract_request_uid
from neurolinker_sdk.config import DEFAULT_BASE_URL
from neurolinker_sdk.errors import NeuroLinkerAPIError


def test_sync_client_uses_default_base_url_when_not_provided() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json={"success": True}, request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        with NeuroLinker(token="nl_dummy", http_client=http_client, timeout_s=1.0) as client:
            payload = client.extraction.list_tasks()

    assert payload["success"] is True
    assert seen["url"] == f"{DEFAULT_BASE_URL}/v1/tasks"


def test_extract_request_uid_accepts_top_level_or_data() -> None:
    assert extract_request_uid({"request_uid": "req-top"}) == "req-top"
    assert extract_request_uid({"data": {"request_uid": "req-data"}}) == "req-data"


def test_extract_request_uid_raises_on_missing_value() -> None:
    with pytest.raises(ValueError):
        extract_request_uid({"success": True})


def test_extract_document_ids_accepts_document_id_or_id() -> None:
    top = {"documents": [{"document_id": "doc-1"}, {"id": "doc-2"}]}
    nested = {"data": {"documents": [{"document_id": "doc-3"}, {"id": "doc-4"}]}}

    assert extract_document_ids(top) == ["doc-1", "doc-2"]
    assert extract_document_ids(nested) == ["doc-3", "doc-4"]


def test_wait_for_request_completion_sync_handles_transient_404() -> None:
    attempts = iter(
        [
            NeuroLinkerAPIError(
                status_code=404,
                method="GET",
                url="https://neurolinker.api.ainexxo.com/v1/request-status/req-1",
                response_text="not found",
            ),
            {"status": "running"},
            {"status": "completed", "request_uid": "req-1"},
        ]
    )

    with NeuroLinker(
        token="nl_dummy", timeout_s=1.0, poll_interval_s=0.0, poll_max_interval_s=0.0
    ) as client:

        def fake_request(_: str):
            item = next(attempts)
            if isinstance(item, Exception):
                raise item
            return item

        client.extraction.status.request = fake_request

        result = client.extraction.wait_for_request("req-1")

    assert result["status"] == "completed"


def test_wait_for_request_sync_stops_on_partial() -> None:
    """``partial`` (some documents completed, the others failed) is terminal."""
    attempts = iter(
        [
            {"status": "processing"},
            {"status": "partial", "completed": 1, "failed": 1},
            {"status": "completed"},
        ]
    )
    calls: list[str] = []

    with NeuroLinker(
        token="nl_dummy", timeout_s=1.0, poll_interval_s=0.0, poll_max_interval_s=0.0
    ) as client:

        def fake_request(request_uid: str):
            calls.append(request_uid)
            return next(attempts)

        client.extraction.status.request = fake_request

        result = client.extraction.wait_for_request("req-1")

    assert result["status"] == "partial"
    assert len(calls) == 2


def test_wait_for_request_sync_does_not_stop_on_pending() -> None:
    """The request status is never ``pending``; it must not end the poll early."""
    attempts = iter([{"status": "pending"}, {"status": "processing"}, {"status": "failed"}])

    with NeuroLinker(
        token="nl_dummy", timeout_s=1.0, poll_interval_s=0.0, poll_max_interval_s=0.0
    ) as client:
        client.extraction.status.request = lambda _: next(attempts)
        result = client.extraction.wait_for_request("req-1")

    assert result["status"] == "failed"


def test_default_terminal_states_are_completed_and_failed() -> None:
    from neurolinker_sdk.extraction.module import EXTRACTION_TERMINAL_STATES
    from neurolinker_sdk.polling import DEFAULT_TERMINAL_STATES

    assert DEFAULT_TERMINAL_STATES == frozenset({"completed", "failed"})
    assert EXTRACTION_TERMINAL_STATES == frozenset({"completed", "failed", "partial"})
