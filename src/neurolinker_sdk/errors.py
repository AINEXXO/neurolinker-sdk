from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


class NeuroLinkerConfigError(RuntimeError):
    """Raised when the SDK is misconfigured (missing base URL, missing token, invalid values)."""


@dataclass
class NeuroLinkerAPIError(RuntimeError):
    """
    Raised for non-2xx responses from the NeuroLinker API.

    We keep both raw response text and optional JSON payload for debugging.
    ``retry_after`` carries the parsed ``Retry-After`` delay in seconds when
    the server supplied a valid value on a 429 response.
    """

    status_code: int
    method: str
    url: str
    response_text: str
    response_json: Optional[object] = None
    retry_after: Optional[float] = None

    @property
    def retry_after_seconds(self) -> Optional[float]:
        """Alias for ``retry_after`` for callers that prefer an explicit unit."""
        return self.retry_after

    def __str__(self) -> str:
        return (
            f"NeuroLinker API request failed: {self.status_code} {self.method} {self.url}\n"
            f"Response: {self.response_text[:2000]}"
        )
