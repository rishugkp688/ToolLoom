"""Anthropic Messages API adapter (also used for Claude models on Command Code)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from .base import HttpProvider, parse_json_args
from .types import (
    Completion,
    Image,
    Message,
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

API_VERSION = "2023-06-01"
_STOP = {"model_context_window_exceeded": "context_overflow"}


class AnthropicProvider(HttpProvider):
    default_max_tokens = 32000

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": API_VERSION,
            **self.extra_headers,
        }
        if self.api_key:
            headers["x-api-key"] = self.api_key
        return headers

    async def list_models(self) -> list[ModelInfo]:
        data = await self._get_json("/models", self._headers())
        return [
            ModelInfo(id=e["id"], provider=self.name, label=e.get("display_name"))
            for e in (data.get("data") or [])
            if isinstance(e, dict) and e.get("id")
        ]

    async def stream(
        self,
        *,
        model: str,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        max_tokens: int | None = None,
    ) -> AsyncIterator[StreamEvent]:
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens or self.default_max_tokens,
            "messages": to_anthropic_messages(messages),
            "stream": True,
        }
        if system:
            payload["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]
        if tools:
            payload["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]

        blocks: dict[int, dict[str, Any]] = {}
        usage = Usage()
        stop = "end_turn"

        async for event, data in self._sse("/messages", payload, self._headers()):
            try:
                frame = json.loads(data)
            except json.JSONDecodeError:
                continue
            kind = frame.get("type", event)
            if kind == "error":
                raise ProviderError(f"{self.name}: {self._redact(json.dumps(frame.get('error')))}")
            if kind == "message_start":
                u = (frame.get("message") or {}).get("usage") or {}
                usage = Usage(
                    input_tokens=int(u.get("input_tokens") or 0),
                    output_tokens=int(u.get("output_tokens") or 0),
                    cache_read_tokens=int(u.get("cache_read_input_tokens") or 0),
                    cache_write_tokens=int(u.get("cache_creation_input_tokens") or 0),
                )
            elif kind == "content_block_start":
                idx = frame["index"]
                block = dict(frame.get("content_block") or {})
                block.setdefault("text", "")
                block["_json"] = ""
                blocks[idx] = block
                if block.get("type") == "tool_use":
                    yield ToolCallDelta(
                        index=idx, id=block.get("id", ""), name=block.get("name", "")
                    )
            elif kind == "content_block_delta":
                block = blocks.setdefault(frame["index"], {"type": "text", "text": "", "_json": ""})
                delta = frame.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta":
                    block["text"] += delta.get("text", "")
                    yield TextDelta(delta.get("text", ""))
                elif dtype == "thinking_delta":
                    block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
                    yield ReasoningDelta(delta.get("thinking", ""))
                elif dtype == "signature_delta":
                    block["signature"] = block.get("signature", "") + delta.get("signature", "")
                elif dtype == "input_json_delta":
                    block["_json"] += delta.get("partial_json", "")
            elif kind == "message_delta":
                reason = (frame.get("delta") or {}).get("stop_reason")
                if reason:
                    stop = _STOP.get(reason, reason)
                u = frame.get("usage") or {}
                if u.get("output_tokens") is not None:
                    usage.output_tokens = int(u["output_tokens"])
                if u.get("input_tokens"):
                    usage.input_tokens = int(u["input_tokens"])

        text, thinking, signature, calls = [], [], None, []
        for _, block in sorted(blocks.items()):
            btype = block.get("type")
            if btype == "text":
                text.append(block["text"])
            elif btype == "thinking":
                thinking.append(block.get("thinking", ""))
                signature = block.get("signature") or signature
            elif btype == "tool_use":
                args = parse_json_args(block["_json"]) if block["_json"] else block.get("input", {})
                calls.append(ToolCall(id=block["id"], name=block["name"], arguments=args))
        message = Message(
            role="assistant",
            content="".join(text),
            tool_calls=calls,
            reasoning="".join(thinking) or None,
            reasoning_signature=signature,
            usage=usage,
            stop_reason=stop,
            model=model,
        )
        yield Completion(message=message, stop_reason=stop, usage=usage)


def _image_block(image: Image) -> dict[str, Any]:
    source = {"type": "base64", "media_type": image.media_type, "data": image.data}
    return {"type": "image", "source": source}


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for m in messages:
        if m.role == "user":
            parts = [{"type": "text", "text": m.content}] if m.content else []
            parts += [_image_block(i) for i in m.images]
            push("user", parts or [{"type": "text", "text": "(empty)"}])
        elif m.role == "tool":
            push(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": m.tool_call_id,
                        "content": (
                            [{"type": "text", "text": m.content or "(image)"}]
                            + [_image_block(i) for i in m.images]
                            if m.images
                            else m.content or "(no output)"
                        ),
                        "is_error": m.is_error,
                    }
                ],
            )
        elif m.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if m.reasoning and m.reasoning_signature:
                blocks.append(
                    {
                        "type": "thinking",
                        "thinking": m.reasoning,
                        "signature": m.reasoning_signature,
                    }
                )
            if m.content:
                blocks.append({"type": "text", "text": m.content})
            for c in m.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                )
            push("assistant", blocks or [{"type": "text", "text": "(empty)"}])
    # Cache the conversation prefix: mark the last block of the final message.
    if out and out[-1]["content"]:
        last = out[-1]["content"][-1]
        if last.get("type") in {"text", "tool_result"}:
            last["cache_control"] = {"type": "ephemeral"}
    return out
