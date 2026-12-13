import json
import os
from typing import AsyncIterator
import httpx

AUTH_STATUS_CODES = {401, 403}
TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 30.0):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.timeout = httpx.Timeout(timeout_seconds, connect=10.0)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Prism LLM Gateway",
        }

    @staticmethod
    def is_transient_error(exc: Exception) -> bool:
        """Returns True for network timeouts/connection issues or retryable HTTP status codes.
        Returns False (fail fast) for 401/403 auth errors and other non-transient 4xx errors.
        """
        if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError)):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            if status in AUTH_STATUS_CODES:
                return False
            return status in TRANSIENT_STATUS_CODES
        return False

    async def generate(self, messages: list[dict], model: str) -> dict:
        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(self.base_url, headers=self._headers(), json=payload)
            response.raise_for_status()
            return response.json()

    async def stream_generate(self, messages: list[dict], model: str) -> AsyncIterator[str]:
        """Yields raw SSE lines (e.g. 'data: {...}' or 'data: [DONE]') as they arrive."""
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream(
                "POST", self.base_url, headers=self._headers(), json=payload
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    yield line