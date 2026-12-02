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
from .bedrock import BedrockProvider
from .commandcode import CommandCodeProvider
from .openai import OpenAIProvider
from .types import (
    EFFORTS,
    Completion,
    Message,
    ModelCaps,
    ModelInfo,
    ProviderError,
    StreamEvent,
    ToolSpec,
)

DEFAULT_CONTEXT_WINDOW = 128_000


# Provider "type" names in config.json -> adapter classes. A new backend is one module
# in this package plus one line here (see the Provider protocol in base.py).
PROVIDER_TYPES = {
    "openai": OpenAIProvider,
    "anthropic": AnthropicProvider,
    "commandcode": CommandCodeProvider,
    "bedrock": BedrockProvider,
}


def build_provider(name: str, spec: dict[str, Any]) -> Provider:
    if not isinstance(spec, dict):
        raise ValueError(f"provider {name!r}: expected a JSON object, not {spec!r}")
    kind = spec.get("type", "openai")
    if not isinstance(kind, str) or kind not in PROVIDER_TYPES:
        raise ValueError(f"provider {name!r}: unknown type {kind!r}")
    api_key = spec.get("api_key")
    if not api_key and spec.get("api_key_env"):
        api_key = os.environ.get(spec["api_key_env"])
    kwargs: dict[str, Any] = {"headers": spec.get("headers")}
    if "efforts" in spec:  # the levels this provider's models accept, overriding the adapter
        efforts = spec["efforts"] or []
        if isinstance(efforts, str):
            efforts = [efforts]
        if not isinstance(efforts, list):
            raise ValueError(f"provider {name!r}: \"efforts\" must be a list of levels")
        kwargs["efforts"] = efforts
    cls = PROVIDER_TYPES[kind]
    if hasattr(cls, "from_spec"):  # adapters configured by more than a URL and a key
        return cls.from_spec(name, spec, **kwargs)
    if not isinstance(spec.get("base_url"), str) or not spec["base_url"]:
        raise ValueError(f"provider {name!r}: needs a \"base_url\"")
    return cls(
        name=name, base_url=spec["base_url"], api_key=api_key, **kwargs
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
            raise ValueError(f"default provider {default_provider!r} is not configured; "
                             f"configured: {', '.join(sorted(providers)) or 'none'}")
        self.providers = providers
        self.default_provider = default_provider
        self.default_model = default_model
        # keyed by "provider:model", so "x" and "<default provider>:x" are the same model
        self._windows = {self._key(r): w for r, w in (context_windows or {}).items()}
        self._catalogue: dict[str, list[ModelInfo]] = {}

    def resolve(self, ref: str | None) -> tuple[Provider, str]:
        ref = ref or self.default_model
        head, sep, tail = ref.partition(":")
        if sep and head in self.providers:
            return self.providers[head], tail
        return self.providers[self.default_provider], ref

    def _key(self, ref: str | None) -> str:
        ref = ref or self.default_model
        head, sep, tail = ref.partition(":")
        if sep and head in self.providers:
            return ref
        return f"{self.default_provider}:{ref}"

    def stream(
        self,
        *,
        model: str | None,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        provider, model_id = self.resolve(model)
        # Command Code can discover a different adapter while opening its first stream.
        if not isinstance(provider, CommandCodeProvider):
            effort = _caps(provider, model_id).clamp(effort)
        kwargs: dict[str, Any] = {"effort": effort} if effort else {}  # old adapters lack it
        events = provider.stream(
            model=model_id, system=system, messages=messages, tools=tools,
            max_tokens=max_tokens, **kwargs,
        )
        return _attribute(events, self.backend(model))

    def backend(self, ref: str | None) -> str:
        """The name of the backend (configured provider) that serves `ref`."""
        return self._key(ref).partition(":")[0]

    def qualify(self, ref: str | None) -> str:
        """`ref` as "<backend>:<model>", so it means the same model whatever the default
        backend is later."""
        return self._key(ref)

    def backends(self) -> list[dict[str, Any]]:
        kinds = {cls: kind for kind, cls in PROVIDER_TYPES.items()}
        return [
            {"name": name, "type": kinds.get(type(p), type(p).__name__),
             "default": name == self.default_provider}
            for name, p in self.providers.items()
        ]

    def capabilities(self, ref: str | None) -> ModelCaps:
        provider, model_id = self.resolve(ref)
        return _caps(provider, model_id)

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
                caps = _caps(self.providers[name], m.id)
                out.append(
                    ModelInfo(id=ref, provider=name, context_window=m.context_window,
                              label=m.label, efforts=caps.efforts)
                )
        return out

    async def unlisted(self, ref: str | None) -> str | None:
        """A warning when `ref`'s backend lists its models and `ref` isn't among them
        (a typo, or a model the backend doesn't serve). None when it is listed or the
        backend lists nothing: some serve ids they don't list, so this never rejects."""
        backend = self.backend(ref)
        model_id = self.resolve(ref)[1]
        await self.list_models()
        listed = self._catalogue.get(backend, [])
        if not listed or any(m.id == model_id for m in listed):
            return None
        return (f"{backend} doesn't list the model {model_id!r}; "
                "the next message may fail. Pick one from the model list.")

    async def context_window(self, ref: str | None) -> int:
        key = self._key(ref)
        if key in self._windows:
            return self._windows[key]
        provider, model_id = self.resolve(ref)
        await self.list_models()
        for m in self._catalogue.get(provider.name, []):
            if m.id == model_id and m.context_window:
                self._windows[key] = m.context_window
                return m.context_window
        known = getattr(provider, "context_window", None)  # optional: what the adapter knows
        window = known(model_id) if callable(known) else None
        if isinstance(window, int) and window > 0:
            self._windows[key] = window
            return window
        return DEFAULT_CONTEXT_WINDOW

    async def aclose(self) -> None:
        for p in self.providers.values():
            close = getattr(p, "aclose", None)
            if close:
                await close()


async def _attribute(
    events: AsyncIterator[StreamEvent], backend: str
) -> AsyncIterator[StreamEvent]:
    """Stamp the final message with the backend that produced it."""
    try:
        async for event in events:
            if isinstance(event, Completion):
                event.message.provider = backend
            yield event
    finally:
        close = getattr(events, "aclose", None)
        if close:  # a stopped turn must close the adapter's stream (and its connection)
            await close()


def _caps(provider: Provider, model: str) -> ModelCaps:
    get = getattr(provider, "capabilities", None)  # adapters written before it existed
    return get(model) if get else ModelCaps(efforts=EFFORTS)
