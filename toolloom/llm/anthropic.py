"""Anthropic Messages API adapter (also used for Claude models on Command Code)."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any

from .base import HttpProvider, guard_stream, parse_json_args
from .types import (
    EFFORTS,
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

API_VERSION = "2023-06-01"
_STOP = {"model_context_window_exceeded": "context_overflow"}
# Errors sent inside the event stream (no HTTP status): error type -> (code, retryable)
_STREAM_ERRORS = {
    "overloaded_error": ("server", True),
    "api_error": ("server", True),
    "rate_limit_error": ("rate_limit", True),
    "authentication_error": ("auth", False),
    "permission_error": ("auth", False),
    "not_found_error": ("not_found", False),
    "invalid_request_error": ("bad_request", False),
}
_FAMILY = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d{1,2}))?(?!\d)")
_OLD = re.compile(r"claude-(\d+)(?:[-.](\d))?(?!\d)")  # version before the family name


def claude_generation(model: str) -> tuple[int, int]:
    """(major, minor) of a Claude model id. Unknown future Claude ids count as newest;
    models that aren't Claude (other models on a Messages-compatible API) as (0, 0),
    so they get no Claude-only settings."""
    name = model.lower().rsplit("/", 1)[-1]
    if "claude" not in name:
        return (0, 0)
    match = _FAMILY.search(name)
    if match is None:
        old = _OLD.search(name)  # claude-3-5-sonnet, claude-2.1
        if old:
            return int(old.group(1)), int(old.group(2) or 0)
        if re.search(r"claude-(instant-)?v\d", name):  # claude-v2, claude-instant-v1
            return (2, 0)
        return (99, 0)
    if match.group(1) in ("fable", "mythos"):
        return (99, 0)
    return int(match.group(2)), int(match.group(3) or 0)


def claude_max_tokens(model: str, default: int = 32000) -> int:
    """A max_tokens a model accepts when the caller sets none: `default` from Claude 3.7
    on (and for models that aren't Claude); Claude 3.5 caps output at 8192, older
    models at 4096."""
    gen = claude_generation(model)
    if gen == (0, 0) or gen >= (3, 7):
        return default
    return min(default, 8192 if gen >= (3, 5) else 4096)


def claude_caps(model: str) -> ModelCaps:
    """Effort levels per Claude generation: none before Opus 4.5; low-high on Opus 4.5;
    adds max on 4.6; xhigh arrived with Opus 4.7."""
    gen = claude_generation(model)
    if gen >= (4, 7):
        return ModelCaps(efforts=EFFORTS)
    if gen >= (4, 6):
        return ModelCaps(efforts=("low", "medium", "high", "max"))
    if gen == (4, 5) and "opus" in model.lower():
        return ModelCaps(efforts=("low", "medium", "high"))
    return ModelCaps(efforts=())


def thinking_config(model: str) -> dict[str, Any] | None:
    """Adaptive thinking with readable summaries on Claude 4.6 and later (4.6 summarizes
    by default; 4.7+ default to empty thinking text). Older models need a fixed budget,
    so they get none."""
    gen = claude_generation(model)
    if gen >= (4, 7):
        return {"type": "adaptive", "display": "summarized"}
    if gen >= (4, 6):
        return {"type": "adaptive"}
    return None


class AnthropicProvider(HttpProvider):
    default_max_tokens = 32000

    def default_caps(self, model: str) -> ModelCaps:
        return claude_caps(model)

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
        effort: str | None = None,
    ) -> AsyncIterator[StreamEvent]:
        payload = anthropic_payload(
            model=model, system=system, messages=messages, tools=tools,
            max_tokens=max_tokens or claude_max_tokens(model, self.default_max_tokens),
            effort=effort,
        )
        payload = {"model": model, **payload, "stream": True}
        async for event in guard_stream(assemble_stream(
            self._frames(payload), name=self.name, model=model, redact=self._redact
        ), self.name, self._redact):
            yield event

    async def _frames(self, payload: dict[str, Any]) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        async for event, data in self._sse("/messages", payload, self._headers()):
            try:
                frame = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(frame, dict):
                yield event, frame


def anthropic_payload(
    *,
    model: str,
    system: str,
    messages: list[Message],
    tools: list[ToolSpec],
    max_tokens: int,
    effort: str | None = None,
) -> dict[str, Any]:
    """A Messages API request body, without "model" and "stream" (Bedrock takes the
    model in the URL and streams by endpoint)."""
    payload: dict[str, Any] = {
        "max_tokens": max_tokens,
        "messages": to_anthropic_messages(messages),
    }
    if effort:
        payload["output_config"] = {"effort": effort}
    thinking_setting = thinking_config(model)
    if thinking_setting:
        payload["thinking"] = thinking_setting
    if system:
        payload["system"] = [
            {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
        ]
    if tools:
        payload["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.input_schema}
            for t in tools
        ]
    return payload


async def assemble_stream(
    frames: AsyncIterator[tuple[str, dict[str, Any]]],
    *,
    name: str,
    model: str,
    redact: Callable[[str], str] = lambda text: text,
) -> AsyncIterator[StreamEvent]:
    """Turn Messages API stream events (event name, decoded frame) into deltas and a
    final Completion. Shared by every transport that carries these events."""
    blocks: dict[int, dict[str, Any]] = {}
    usage = Usage()
    stop = None
    done = False

    async for event, frame in frames:
        kind = frame.get("type", event)
        if kind == "error":
            error = frame.get("error") or {}
            code, retryable = _STREAM_ERRORS.get(
                error.get("type") if isinstance(error, dict) else None, (None, False)
            )
            raise ProviderError(
                f"{name}: {redact(json.dumps(error))}",
                code=code, retryable=retryable,
            )
        if kind == "message_stop":
            done = True
            break
        if kind == "message_start":
            u = (frame.get("message") or {}).get("usage") or {}
            usage = Usage(
                input_tokens=int(u.get("input_tokens") or 0),
                output_tokens=int(u.get("output_tokens") or 0),
                cache_read_tokens=int(u.get("cache_read_input_tokens") or 0),
                cache_write_tokens=int(u.get("cache_creation_input_tokens") or 0),
            )
        elif kind == "content_block_start":
            idx = _index(frame, name)
            block = dict(frame.get("content_block") or {})
            block.setdefault("text", "")
            block["_json"] = ""
            blocks[idx] = block
            if block.get("type") == "tool_use":
                yield ToolCallDelta(
                    index=idx, id=block.get("id", ""), name=block.get("name", "")
                )
        elif kind == "content_block_delta":
            block = blocks.setdefault(
                _index(frame, name), {"type": "text", "text": "", "_json": ""}
            )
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

    if stop is None and not done:
        raise ProviderError(
            f"{name}: stream ended before the message finished",
            retryable=True, code="connection",
        )
    stop = stop or "end_turn"
    text, thinking, calls, raw = [], [], [], []
    for _, block in sorted(blocks.items()):
        btype = block.get("type")
        if btype == "text":
            text.append(block["text"])
            raw.append({"type": "text", "text": block["text"]})
        elif btype == "thinking":
            thinking.append(block.get("thinking", ""))
            item = {"type": "thinking", "thinking": block.get("thinking", "")}
            if block.get("signature"):  # Claude signs its thinking; others may not
                item["signature"] = block["signature"]
            raw.append(item)
        elif btype == "tool_use":
            args = parse_json_args(block["_json"]) if block["_json"] else block.get("input", {})
            call_id, tool = block.get("id", ""), block.get("name", "")
            calls.append(ToolCall(id=call_id, name=tool, arguments=args))
            raw.append({"type": "tool_use", "id": call_id, "name": tool, "input": args})
        elif btype:  # redacted_thinking and anything newer: keep it to send back as is
            raw.append({k: v for k, v in block.items()
                        if not k.startswith("_") and not (k == "text" and not v)})
    signature = next((b["signature"] for b in reversed(raw) if b.get("signature")), None)
    message = Message(
        role="assistant",
        content="".join(text),
        tool_calls=calls,
        reasoning="".join(thinking) or None,
        reasoning_signature=signature,
        raw={"anthropic": raw} if raw else None,
        usage=usage,
        stop_reason=stop,
        model=model,
    )
    yield Completion(message=message, stop_reason=stop, usage=usage)


def _index(frame: dict[str, Any], name: str) -> int:
    idx = frame.get("index")
    if not isinstance(idx, int) or isinstance(idx, bool):
        raise ProviderError(
            f"{name}: malformed stream event: {frame.get('type')} without a block index",
            retryable=True, code="provider",
        )
    return idx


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
            # the API rejects empty and whitespace-only text blocks
            parts = [{"type": "text", "text": m.content}] if m.content.strip() else []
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
                            [{"type": "text", "text": m.content if m.content.strip()
                              else "(image)"}]
                            + [_image_block(i) for i in m.images]
                            if m.images
                            else m.content if m.content.strip() else "(no output)"
                        ),
                        "is_error": m.is_error,
                    }
                ],
            )
        elif m.role == "assistant" and m.raw and m.raw.get("anthropic"):
            # Replay the response block for block: thinking blocks must come back unchanged.
            # Unsigned thinking (a model that doesn't sign, a cut-off stream) is rejected.
            push("assistant", [
                dict(b) for b in m.raw["anthropic"]
                if not (b.get("type") == "text" and not b.get("text", "").strip())
                and not (b.get("type") == "thinking" and not b.get("signature"))
            ] or [{"type": "text", "text": "(empty)"}])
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
            if m.content.strip():  # the API rejects whitespace-only text blocks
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
