from __future__ import annotations

import re
from typing import Any, Dict

import httpx

from ..errors import NeuroLinkerConfigError
from ..http import _build_url, _json_headers, _raise_for_status

# Same rule as the backend (letters, digits, "_" and "-"); it also keeps the
# name safe to put in the URL path.
_KEY_NAME_RE = re.compile(r"[A-Za-z0-9_-]+")


def _validate_key_name(name: str) -> None:
    if not isinstance(name, str) or not _KEY_NAME_RE.fullmatch(name):
        raise NeuroLinkerConfigError(
            "name must be a non-empty string of letters, digits, '_' or '-' "
            f"(a key name from external_keys.list()). Got: {name!r}"
        )


class ExternalKeysResource:
    """Third-party keys (vector DB, embedding model) NeuroLinker saved for you.

    A key given as ``api_key`` on the vector DB config of a load job or on an
    external embedding vector is kept per user until deleted. Values are never
    returned: only names, kinds, services and dates.
    """

    def __init__(self, base_url: str, token: str, client: httpx.Client):
        self._base_url = base_url
        self._token = token
        self._client = client

    def list(self) -> Dict[str, Any]:
        """GET /v1/management/external-keys

        Returns ``{"keys": [{"name", "kind", "service", "vector_field",
        "created_at", "updated_at"}, ...]}``; ``kind`` is ``"vector_db"`` or
        ``"embedding"``.
        """
        resp = self._client.get(
            _build_url(self._base_url, "/v1/management/external-keys"),
            headers=_json_headers(self._token),
        )
        _raise_for_status(resp)
        return resp.json()

    def delete(self, name: str) -> None:
        """DELETE /v1/management/external-keys/{name}

        Deletes the key and every version of it. Idempotent: a key that is
        already gone also succeeds. A run still waiting to use the key fails.
        """
        _validate_key_name(name)

        resp = self._client.delete(
            _build_url(self._base_url, f"/v1/management/external-keys/{name}"),
            headers=_json_headers(self._token),
        )
        _raise_for_status(resp)
        return None


class AsyncExternalKeysResource:
    def __init__(self, base_url: str, token: str, client: httpx.AsyncClient):
        self._base_url = base_url
        self._token = token
        self._client = client

    async def list(self) -> Dict[str, Any]:
        """Async version of :meth:`ExternalKeysResource.list`."""
        resp = await self._client.get(
            _build_url(self._base_url, "/v1/management/external-keys"),
            headers=_json_headers(self._token),
        )
        _raise_for_status(resp)
        return resp.json()

    async def delete(self, name: str) -> None:
        """Async version of :meth:`ExternalKeysResource.delete`."""
        _validate_key_name(name)

        resp = await self._client.delete(
            _build_url(self._base_url, f"/v1/management/external-keys/{name}"),
            headers=_json_headers(self._token),
        )
        _raise_for_status(resp)
        return None
