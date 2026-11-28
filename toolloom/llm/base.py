"""Provider protocol and shared HTTP/SSE plumbing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx

from .types import Message, ModelInfo, ProviderError, StreamEvent, ToolSpec

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 529}


class Provider(Protocol):
    """An LLM backend. Implementations translate to/from one wire format."""

    name: str

    def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]: ...

    async def list_models(self) -> list[ModelInfo]: ...


class HttpProvider:
    """Base class with retrying SSE POST and JSON GET helpers."""

    name = "http"

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None = None,
        headers: dict[str, str] | None = None,
        client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.extra_headers = headers or {}
        self._client = client
        self.max_retries = max_retries

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=20.0, read=600.0, write=60.0, pool=20.0)
            )
        return self._client

    def _redact(self, text: str) -> str:
        return text.replace(self.api_key, "***") if self.api_key else text

    async def _sse(
        self, path: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> AsyncIterator[tuple[str, str]]:
        """POST and yield (event, data). Retries only before any byte was received."""
        url = f"{self.base_url}{path}"
        attempt = 0
        while True:
            attempt += 1
            try:
                async with self._get_client().stream(
                    "POST", url, json=payload, headers=headers
                ) as response:
                    if response.status_code >= 400:
                        body = (await response.aread()).decode("utf-8", "replace")
                        if response.status_code in RETRYABLE_STATUS and attempt <= self.max_retries:
                            await asyncio.sleep(_backoff(attempt, response.headers))
                            continue
                        raise ProviderError(
                            f"{self.name} HTTP {response.status_code}: {self._redact(body)[:1000]}",
                            status=response.status_code,
                        )
                    async for event in _parse_sse(response):
                        yield event
                    return
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                if attempt <= self.max_retries:
                    await asyncio.sleep(_backoff(attempt, {}))
                    continue
                raise ProviderError(f"{self.name}: cannot connect to {url}: {exc}") from exc
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"{self.name}: transport error: {exc!r}", retryable=True
                ) from exc

    async def _get_json(self, path: str, headers: dict[str, str]) -> Any:
        try:
            response = await self._get_client().get(f"{self.base_url}{path}", headers=headers)
        except httpx.HTTPError as exc:
            raise ProviderError(f"{self.name}: {exc!r}") from exc
        if response.status_code >= 400:
            raise ProviderError(
                f"{self.name} HTTP {response.status_code}: {self._redact(response.text)[:500]}",
                status=response.status_code,
            )
        return response.json()

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None


def _backoff(attempt: int, headers: Any) -> float:
    retry_after = headers.get("retry-after") if headers else None
    if retry_after:
        try:
            return min(float(retry_after), 30.0)
        except ValueError:
            pass
    return min(2.0 ** (attempt - 1), 16.0)


async def _parse_sse(response: httpx.Response) -> AsyncIterator[tuple[str, str]]:
    event = "message"
    data: list[str] = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield event, "\n".join(data)
            event, data = "message", []
        elif line.startswith(":"):
            continue
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        yield event, "\n".join(data)


def parse_json_args(raw: str) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}
    return value if isinstance(value, dict) else {"value": value}
