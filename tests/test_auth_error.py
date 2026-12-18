import os

import pytest

from neurolinker_sdk import NeuroLinker, NeuroLinkerAPIError

# A real deployment answers the call, so this is a live test: it runs only when
# NEUROLINKER_BASE_URL names the deployment to call.
pytestmark = pytest.mark.skipif(
    not os.getenv("NEUROLINKER_BASE_URL"),
    reason="Set NEUROLINKER_BASE_URL to run this live test.",
)


def test_auth_error_raises_on_invalid_token():
    # Auth error handling is module-agnostic; list_tasks is just a cheap vector.
    client = NeuroLinker(token="nl_invalid")
    try:
        with pytest.raises(NeuroLinkerAPIError):
            client.extraction.list_tasks()
    finally:
        client.close()
