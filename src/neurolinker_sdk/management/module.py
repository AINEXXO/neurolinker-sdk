from __future__ import annotations

import httpx

from .buckets import AsyncBucketsResource, BucketsResource
from .external_keys import AsyncExternalKeysResource, ExternalKeysResource


class ManagementModule:
    """Management module: buckets and saved third-party keys."""

    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        client: httpx.Client,
    ):
        self.buckets = BucketsResource(base_url, token, client)
        self.external_keys = ExternalKeysResource(base_url, token, client)


class AsyncManagementModule:
    def __init__(
        self,
        *,
        base_url: str,
        token: str,
        client: httpx.AsyncClient,
    ):
        self.buckets = AsyncBucketsResource(base_url, token, client)
        self.external_keys = AsyncExternalKeysResource(base_url, token, client)
