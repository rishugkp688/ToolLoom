"""Command Code Provider API (https://api.commandcode.ai/provider/v1).

One key, two wire formats: each model speaks the endpoints its ``/models`` entry lists
in ``supported_endpoints`` (Claude only ``/messages``, most others
``/chat/completions``). Requests follow the upstream OpenAI and Anthropic schemas and
are passed through, so effort and thinking settings work the same as upstream.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from .anthropic import AnthropicProvider
from .base import HttpProvider
from .openai import OpenAIProvider
from .types import ModelCaps, ModelInfo, StreamEvent


class CommandCodeProvider:
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str | None,
        headers: dict[str, str] | None = None,
        efforts: list[str] | None = None,
    ) -> None:
        self.name = name
        common = {"name": name, "base_url": base_url, "api_key": api_key, "headers": headers,
                  "efforts": efforts}
        self.openai = OpenAIProvider(**common)
        self.anthropic = AnthropicProvider(**common)
        self._endpoints: dict[str, list[str]] = {}  # model id -> supported_endpoints
        self._listed = False

    def _pick(self, model: str) -> HttpProvider:
        endpoints = self._endpoints.get(model)
        if endpoints:  # prefer Chat Completions when a model speaks both
            return self.openai if "/chat/completions" in endpoints else self.anthropic
        return self.anthropic if "claude" in model.lower() else self.openai

    async def stream(
        self, *, model: str, effort: str | None = None, **kwargs: Any
    ) -> AsyncIterator[StreamEvent]:
        if not self._listed:  # routing needs supported_endpoints; fetch them once
            try:
                await self.list_models()
            except Exception:  # noqa: BLE001 - fall back to the name-based guess
                self._listed = True
        adapter = self._pick(model)
        effort = adapter.capabilities(model).clamp(effort)
        async for event in adapter.stream(model=model, effort=effort, **kwargs):
            yield event

    def capabilities(self, model: str) -> ModelCaps:
        return self._pick(model).capabilities(model)

    async def list_models(self) -> list[ModelInfo]:
        data = await self.openai._get_json("/models", self.openai._headers())
        self._listed = True
        for entry in data.get("data", []) if isinstance(data, dict) else []:
            if isinstance(entry, dict) and entry.get("id") and entry.get("supported_endpoints"):
                self._endpoints[str(entry["id"])] = list(entry["supported_endpoints"])
        return self.openai.parse_models(data)

    async def aclose(self) -> None:
        await self.openai.aclose()
        await self.anthropic.aclose()
