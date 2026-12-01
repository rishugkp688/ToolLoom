"""Provider protocol and shared HTTP/SSE plumbing."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx

from .types import EFFORTS, Message, ModelCaps, ModelInfo, ProviderError, StreamEvent, ToolSpec

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504, 529}


class Provider(Protocol):
    """An LLM backend. Implementations translate to/from one wire format.

    To add one (Bedrock, Vertex, a new API...): implement ``stream`` (translating
    the neutral types, ``max_tokens`` and ``effort`` to the wire), ``list_models`` and
    ``capabilities``, then register the class in ``gateway.PROVIDER_TYPES``.
    Subclassing ``HttpProvider`` gives retries, redaction and the ``efforts`` config
    override for free; then only ``default_caps`` needs writing.

    Optional: ``context_window(model) -> int | None``, the model's window when the
    model list doesn't carry it (the gateway asks before assuming its default).
    """

    name: str

    def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]: ...

    async def list_models(self) -> list[ModelInfo]: ...

    def capabilities(self, model: str) -> ModelCaps: ...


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
        efforts: list[str] | None = None,
    ) -> None:
        self.name = name
        # "efforts" in the provider's config overrides what the adapter assumes.
        self.effort_override = (
            tuple(e for e in EFFORTS if e in {str(x).strip().lower() for x in efforts})
            if efforts is not None
            else None
        )
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.extra_headers = headers or {}
        self._client = client
        self.max_retries = max_retries

    def capabilities(self, model: str) -> ModelCaps:
        if self.effort_override is not None:
            return dataclasses.replace(self.default_caps(model), efforts=self.effort_override)
        return self.default_caps(model)

    def default_caps(self, model: str) -> ModelCaps:
        """What this API accepts for `model`. Adapters override this."""
        return ModelCaps()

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
                            retryable=response.status_code in RETRYABLE_STATUS,
                        )
                    async for event in _parse_sse(response):
                        yield event
                    return
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
                if attempt <= self.max_retries:
                    await asyncio.sleep(_backoff(attempt, {}))
                    continue
                raise ProviderError(
                    f"{self.name}: cannot connect to {url}: {exc}",
                    retryable=True, code="connection",
                ) from exc
            except httpx.HTTPError as exc:
                raise ProviderError(
                    f"{self.name}: transport error: {exc!r}", retryable=True, code="connection"
                ) from exc

    async def _get_json(self, path: str, headers: dict[str, str]) -> Any:
        try:
            response = await self._get_client().get(f"{self.base_url}{path}", headers=headers)
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name}: {exc!r}", retryable=True, code="connection"
            ) from exc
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
