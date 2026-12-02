"""OpenAI-compatible Chat Completions adapter.

Works with Command Code (open models), OpenAI, OpenRouter, and local servers
such as Ollama, LM Studio, llama.cpp and vLLM.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from .base import HttpProvider, guard_stream, parse_json_args
from .types import (
    Completion,
    Image,
    Message,
    ModelCaps,
    ModelInfo,
    ProviderError,
    ReasoningDelta,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolSpec,
    Usage,
)

# Chat Completions' reasoning_effort levels. Servers that take more (some accept
# "xhigh") can say so with "efforts" in the provider's config.
OPENAI_EFFORTS = ("low", "medium", "high")

_FINISH = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "length": "max_tokens",
    "content_filter": "refusal",
}


class OpenAIProvider(HttpProvider):
    def default_caps(self, model: str) -> ModelCaps:
        return ModelCaps(efforts=OPENAI_EFFORTS)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def list_models(self) -> list[ModelInfo]:
        return self.parse_models(await self._get_json("/models", self._headers()))

    def parse_models(self, data: Any) -> list[ModelInfo]:
        entries = data.get("data", data.get("models", [])) if isinstance(data, dict) else data
        models = []
        for entry in entries or []:
            if isinstance(entry, str):
                models.append(ModelInfo(id=entry, provider=self.name))
            elif isinstance(entry, dict) and (entry.get("id") or entry.get("name")):
                window = entry.get("context_length") or entry.get("context_window")
                models.append(
                    ModelInfo(
                        id=str(entry.get("id") or entry.get("name")),
                        provider=self.name,
                        context_window=window if isinstance(window, int) else None,
                        label=entry.get("display_name") or entry.get("label"),
                    )
                )
        return models

    async def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
        effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        # Built outside the guard: a bug in our own conversion is not a provider error.
        payload = self._payload(model, system, messages, tools, max_tokens, effort)
        async for event in guard_stream(self._parse(model, payload), self.name, self._redact):
            yield event

    def _payload(
        self,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None,
        effort: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": to_openai_messages(system, messages),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in tools
            ]
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if effort:
            payload["reasoning_effort"] = effort
        return payload

    async def _parse(self, model: str, payload: dict[str, Any]) -> AsyncIterator[StreamEvent]:
        text: list[str] = []
        reasoning: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        announced: set[int] = set()
        usage = Usage()
        finish: str | None = None
        done = False

        async for _event, data in self._sse("/chat/completions", payload, self._headers()):
            if data.strip() == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):  # a keep-alive or a non-standard ping
                continue
            if chunk.get("error"):
                raise ProviderError(f"{self.name}: {self._redact(json.dumps(chunk['error']))}")
            if isinstance(chunk.get("usage"), dict):
                usage = _usage(chunk["usage"])
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(piece, str) and piece:
                    reasoning.append(piece)
                    yield ReasoningDelta(piece)
                if delta.get("content"):
                    text.append(delta["content"])
                    yield TextDelta(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", len(calls)))
                    acc = calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                    fn = tc.get("function") or {}
                    acc["id"] = tc.get("id") or acc["id"]
                    acc["name"] += fn.get("name") or ""
                    acc["args"] += fn.get("arguments") or ""
                    if idx not in announced and acc["name"]:
                        announced.add(idx)
                        yield ToolCallDelta(index=idx, id=acc["id"], name=acc["name"])
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]

        if finish is None and not done:
            raise ProviderError(
                f"{self.name}: stream ended before the completion finished",
                retryable=True, code="connection",
            )

        tool_calls = [
            ToolCall(
                id=acc["id"] or f"call_{idx}",
                name=acc["name"],
                arguments=parse_json_args(acc["args"]),
            )
            for idx, acc in sorted(calls.items())
        ]
        stop = _FINISH.get(finish or "", finish or "end_turn")
        if tool_calls and stop == "end_turn":
            stop = "tool_use"
        message = Message(
            role="assistant",
            content="".join(text),
            tool_calls=tool_calls,
            reasoning="".join(reasoning) or None,
            usage=usage,
            stop_reason=stop,
            model=model,
        )
        yield Completion(message=message, stop_reason=stop, usage=usage)


def _usage(raw: dict[str, Any]) -> Usage:
    prompt = int(raw.get("prompt_tokens") or 0)
    cached = int((raw.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return Usage(
        input_tokens=prompt - cached,
        output_tokens=int(raw.get("completion_tokens") or 0),
        cache_read_tokens=cached,
    )


def _image_part(image: Image) -> dict[str, Any]:
    url = f"data:{image.media_type};base64,{image.data}"
    return {"type": "image_url", "image_url": {"url": url}}


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    # Chat Completions has no images inside tool results, so images a tool returned are
    # sent in a user message right after that batch of tool results.
    pending: list[Image] = []

    def flush() -> None:
        if pending:
            text = "Images returned by the tool calls above:"
            parts = [{"type": "text", "text": text}, *map(_image_part, pending)]
            out.append({"role": "user", "content": parts})
            pending.clear()

    for m in messages:
        if m.role != "tool":
            flush()
        if m.role == "user":
            if m.images:
                parts = [{"type": "text", "text": m.content}] if m.content else []
                out.append({"role": "user", "content": parts + list(map(_image_part, m.images))})
            else:
                out.append({"role": "user", "content": m.content})
        elif m.role == "assistant":
            item: dict[str, Any] = {"role": "assistant", "content": m.content or None}
            if m.reasoning:
                # DeepSeek-style thinking models need their reasoning echoed back
                # inside a tool-use loop; other servers ignore the field.
                item["reasoning_content"] = m.reasoning
            if m.tool_calls:
                item["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in m.tool_calls
                ]
            out.append(item)
        elif m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
            pending.extend(m.images)
    flush()
    return out
