"""The LLM gateway: one entry point over any number of providers.

Model references are ``"<provider>:<model>"`` or just ``"<model>"`` (which uses
the default provider). Example: ``"ollama:qwen3:8b"``, ``"deepseek/deepseek-v4-flash"``.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any

from .anthropic import AnthropicProvider
from .base import Provider
from .openai import OpenAIProvider
from .types import Message, ModelInfo, ProviderError, StreamEvent, ToolSpec

DEFAULT_CONTEXT_WINDOW = 128_000


class CommandCodeProvider:
    """Command Code Provider API: Claude models speak /messages, others /chat/completions."""

    def __init__(self, *, name: str, base_url: str, api_key: str | None, headers=None):
        self.name = name
        self.openai = OpenAIProvider(name=name, base_url=base_url, api_key=api_key, headers=headers)
        self.anthropic = AnthropicProvider(
            name=name, base_url=base_url, api_key=api_key, headers=headers
        )

    def _pick(self, model: str):
        return self.anthropic if "claude" in model.lower() else self.openai

    def stream(self, *, model: str, **kwargs: Any) -> AsyncIterator[StreamEvent]:
        return self._pick(model).stream(model=model, **kwargs)

    async def list_models(self) -> list[ModelInfo]:
        return await self.openai.list_models()


PROVIDER_TYPES = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "commandcode": CommandCodeProvider,
}


def build_provider(name: str, spec: dict[str, Any]) -> Provider:
    kind = spec.get("type", "openai")
    if kind not in PROVIDER_TYPES:
        raise ValueError(f"provider {name!r}: unknown type {kind!r}")
    api_key = spec.get("api_key")
    if not api_key and spec.get("api_key_env"):
        api_key = os.environ.get(spec["api_key_env"])
    return PROVIDER_TYPES[kind](
        name=name, base_url=spec["base_url"], api_key=api_key, headers=spec.get("headers")
    )


class Gateway:
    def __init__(
        self,
        providers: dict[str, Provider],
        *,
        default_provider: str,
        default_model: str,
        context_windows: dict[str, int] | None = None,
    ) -> None:
        if default_provider not in providers:
            raise ValueError(f"default provider {default_provider!r} is not configured")
        self.providers = providers
        self.default_provider = default_provider
        self.default_model = default_model
        self._windows = dict(context_windows or {})
        self._catalogue: dict[str, list[ModelInfo]] = {}

    def resolve(self, ref: str | None) -> tuple[Provider, str]:
        ref = ref or self.default_model
        head, sep, tail = ref.partition(":")
        if sep and head in self.providers:
            return self.providers[head], tail
        return self.providers[self.default_provider], ref

    def stream(
        self,
        *,
        model: str | None,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        provider, model_id = self.resolve(model)
        return provider.stream(
            model=model_id, system=system, messages=messages, tools=tools, max_tokens=max_tokens
        )

    async def list_models(self, refresh: bool = False) -> list[ModelInfo]:
        async def fetch(name: str, provider: Provider) -> None:
            if refresh or name not in self._catalogue:
                try:
                    self._catalogue[name] = await asyncio.wait_for(provider.list_models(), 15)
                except (ProviderError, TimeoutError, Exception):  # noqa: BLE001 - best effort
                    self._catalogue[name] = []

        await asyncio.gather(*(fetch(n, p) for n, p in self.providers.items()))
        out = []
        for name, models in self._catalogue.items():
            for m in models:
                ref = m.id if name == self.default_provider else f"{name}:{m.id}"
                out.append(
                    ModelInfo(id=ref, provider=name, context_window=m.context_window, label=m.label)
                )
        return out

    async def context_window(self, ref: str | None) -> int:
        ref = ref or self.default_model
        if ref in self._windows:
            return self._windows[ref]
        provider, model_id = self.resolve(ref)
        await self.list_models()
        for m in self._catalogue.get(provider.name, []):
            if m.id == model_id and m.context_window:
                self._windows[ref] = m.context_window
                return m.context_window
        return DEFAULT_CONTEXT_WINDOW

    async def aclose(self) -> None:
        for p in self.providers.values():
            for inner in (p, getattr(p, "openai", None), getattr(p, "anthropic", None)):
                close = getattr(inner, "aclose", None)
                if close:
                    await close()
