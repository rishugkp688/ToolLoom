"""Scripted provider for tests and offline development."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any

from .types import (
    Completion,
    Message,
    ModelInfo,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolCallDelta,
    ToolSpec,
    Usage,
)

Script = Callable[[list[Message], list[ToolSpec]], Message]


class FakeProvider:
    """Replays queued replies. Each reply is a Message, a str, or a callable.

    A callable receives (messages, tools) and returns a Message, which lets a test
    react to tool results. When the queue is empty it echoes the last user text.
    """

    name = "fake"

    def __init__(self, replies: list[Any] | None = None, context_window: int = 100_000):
        self.replies = list(replies or [])
        self.requests: list[dict[str, Any]] = []
        self.context_window = context_window

    def queue(self, *replies: Any) -> None:
        self.replies.extend(replies)

    async def list_models(self) -> list[ModelInfo]:
        return [ModelInfo(id="fake", provider="fake", context_window=self.context_window)]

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
        self.requests.append(
            {"model": model, "system": system, "messages": list(messages), "tools": tools,
             "effort": effort}
        )
        if self.replies:
            reply = self.replies.pop(0)
        else:
            last = next((m.content for m in reversed(messages) if m.role == "user"), "")
            reply = f"echo: {last}"
        if callable(reply):
            reply = reply(messages, tools)
        if isinstance(reply, str):
            reply = Message(role="assistant", content=reply)
        if isinstance(reply, Exception):
            raise reply
        if reply.content:
            yield TextDelta(reply.content)
        for i, call in enumerate(reply.tool_calls):
            yield ToolCallDelta(index=i, id=call.id, name=call.name)
        prompt = sum(len(m.content) for m in messages) // 4 + len(system) // 4
        usage = Usage(input_tokens=prompt, output_tokens=max(1, len(reply.content) // 4))
        stop = "tool_use" if reply.tool_calls else (reply.stop_reason or "end_turn")
        reply.usage, reply.stop_reason, reply.model = usage, stop, model
        yield Completion(message=reply, stop_reason=stop, usage=usage)


def call(name: str, call_id: str = "c1", text: str = "", **arguments: Any) -> Message:
    """Helper: an assistant message that requests one tool call."""
    return Message(
        role="assistant",
        content=text,
        tool_calls=[ToolCall(id=call_id, name=name, arguments=arguments)],
    )
