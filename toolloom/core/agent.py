"""The agent loop. Interface-agnostic: it yields plain-dict events.

Event types:
  user, text_delta, reasoning_delta, tool_call_delta, assistant, tool_start,
  tool_result, compaction, notice, error, done
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..llm.gateway import Gateway
from ..llm.types import (
    Completion,
    Image,
    Message,
    ProviderError,
    ReasoningDelta,
    TextDelta,
    ToolCall,
    ToolCallDelta,
)
from ..tools.hub import ToolHub
from .context import ContextConfig, ContextManager
from .session import Session

Event = dict[str, Any]
# Return True to run the call, False to refuse it. Default: run everything.
Approver = Callable[[ToolCall], Awaitable[bool]]

CONTINUE_PROMPT = (
    "[Your previous reply hit the output token limit and was cut off. Continue exactly "
    "where you stopped, without repeating anything.]"
)


@dataclass
class AgentConfig:
    max_steps: int = 200
    max_output_tokens: int | None = None
    auto_continue: int = 2
    auto_title: bool = True


class Agent:
    def __init__(
        self,
        *,
        session: Session,
        gateway: Gateway,
        hub: ToolHub,
        system_prompt: Callable[[], str],
        model: str | None = None,
        config: AgentConfig | None = None,
        context: ContextConfig | None = None,
        approve: Approver | None = None,
    ) -> None:
        self.session = session
        self.gateway = gateway
        self.hub = hub
        self.system_prompt = system_prompt
        self.model = model or session.meta.get("model") or gateway.default_model
        self.config = config or AgentConfig()
        self.context = ContextManager(session, gateway, context)
        self.approve = approve
        self._steering: list[Message] = []

    def steer(self, text: str, images: list[Image] | None = None) -> None:
        """Queue a user message to be delivered at the next step of a running turn."""
        self._steering.append(Message(role="user", content=text, images=list(images or [])))

    async def compact(self, focus: str | None = None) -> Event | None:
        window = await self.gateway.context_window(self.model)
        summary = await self.context.compact(self.model, window, force=True, focus=focus)
        if summary is None:
            return None
        return {"type": "compaction", "summary": summary, "auto": False}

    async def run(self, text: str, images: list[Image] | None = None) -> AsyncIterator[Event]:
        """Run one turn. Also names the session with an AI title on its first turn."""
        title_task = None
        if self.config.auto_title and self.session.meta.get("title_source") not in ("auto", "user"):
            from .titles import generate_title

            title_task = asyncio.create_task(generate_title(self.gateway, self.model, text))
        try:
            async for event in self._run(text, list(images or [])):
                if event["type"] == "done" and title_task is not None:
                    try:
                        title = await asyncio.wait_for(asyncio.shield(title_task), 15)
                    except (TimeoutError, Exception):  # noqa: BLE001
                        title = None
                    title_task = None
                    if title:
                        self.session.update_meta(title=title, title_source="auto")
                        yield {"type": "title", "title": title}
                yield event
        finally:
            if title_task is not None and not title_task.done():
                title_task.cancel()

    async def _run(self, text: str, images: list[Image]) -> AsyncIterator[Event]:
        self.session.append(Message(role="user", content=text, images=images))
        self.session.update_meta(model=self.model)
        yield {"type": "user", "content": text, "images": _image_dicts(images)}
        window = await self.gateway.context_window(self.model)
        continuations = 0
        overflow_retry = False

        for _step in range(self.config.max_steps):
            while self._steering:
                note = self._steering.pop(0)
                self.session.append(note)
                yield {
                    "type": "user",
                    "content": note.content,
                    "images": _image_dicts(note.images),
                    "steered": True,
                }

            system = self.system_prompt()
            if self.context.maybe_prune(system, window):
                yield {"type": "notice", "text": "Pruned old tool outputs to save context."}
            if self.context.needs_compaction(system, window):
                try:
                    summary = await self.context.compact(self.model, window)
                    if summary:
                        yield {"type": "compaction", "summary": summary, "auto": True}
                except Exception as exc:  # noqa: BLE001
                    yield {"type": "notice", "text": f"Compaction failed: {exc}"}

            view = self.context.view()
            completion: Completion | None = None
            partial: list[str] = []
            try:
                async for event in self.gateway.stream(
                    model=self.model,
                    system=system,
                    messages=view,
                    tools=self.hub.tool_specs(),
                    max_tokens=self.config.max_output_tokens,
                ):
                    if isinstance(event, TextDelta):
                        partial.append(event.text)
                        yield {"type": "text_delta", "text": event.text}
                    elif isinstance(event, ReasoningDelta):
                        yield {"type": "reasoning_delta", "text": event.text}
                    elif isinstance(event, ToolCallDelta):
                        yield {"type": "tool_call_delta", "id": event.id, "name": event.name}
                    elif isinstance(event, Completion):
                        completion = event
            except asyncio.CancelledError:
                if partial:
                    self.session.append(
                        Message(
                            role="assistant",
                            content="".join(partial),
                            stop_reason="interrupted",
                            model=self.model,
                        )
                    )
                raise
            except ProviderError as exc:
                if exc.is_context_overflow and not overflow_retry:
                    overflow_retry = True
                    yield {"type": "notice", "text": "Context overflow — compacting and retrying."}
                    try:
                        summary = await self.context.compact(self.model, window, force=True)
                    except Exception as inner:  # noqa: BLE001
                        yield {"type": "error", "message": f"{exc} (compaction failed: {inner})"}
                        yield {"type": "done", "stop_reason": "error"}
                        return
                    if summary:
                        yield {"type": "compaction", "summary": summary, "auto": True}
                        continue
                yield {"type": "error", "message": str(exc)}
                yield {"type": "done", "stop_reason": "error"}
                return

            if completion is None:
                yield {"type": "error", "message": "provider stream ended without a completion"}
                yield {"type": "done", "stop_reason": "error"}
                return

            message = completion.message
            self.session.append(message)
            if completion.usage.context_tokens:
                self.context.calibrate(system, view, completion.usage.context_tokens)
            yield {
                "type": "assistant",
                "message": message.to_dict(),
                "context_tokens": completion.usage.context_tokens,
                "context_window": window,
            }

            if not message.tool_calls:
                if (
                    completion.stop_reason == "max_tokens"
                    and continuations < self.config.auto_continue
                ):
                    continuations += 1
                    self.session.append(Message(role="user", content=CONTINUE_PROMPT))
                    continue
                if self._steering:
                    continue
                yield {"type": "done", "stop_reason": completion.stop_reason}
                return

            calls = list(message.tool_calls)
            for index, call in enumerate(calls):
                yield {
                    "type": "tool_start",
                    "id": call.id,
                    "name": call.name,
                    "arguments": call.arguments,
                }
                started = time.monotonic()
                images: list[Image] = []
                try:
                    if self.approve is not None and not await self.approve(call):
                        output, is_error = "The user declined this tool call.", True
                    else:
                        result = await self.hub.call(call.name, call.arguments)
                        output, is_error = result.text, result.is_error
                        images = result.images
                except asyncio.CancelledError:
                    for pending in calls[index:]:
                        self.session.append(
                            Message(
                                role="tool",
                                tool_call_id=pending.id,
                                name=pending.name,
                                content="[interrupted by the user]",
                                is_error=True,
                            )
                        )
                    raise
                except Exception as exc:  # noqa: BLE001 - surface to the model, never crash
                    output, is_error = f"{type(exc).__name__}: {exc}", True
                duration_ms = int((time.monotonic() - started) * 1000)
                content = self.context.spill(
                    output or ("(image)" if images else "(no output)"), call.id
                )
                self.session.append(
                    Message(
                        role="tool",
                        tool_call_id=call.id,
                        name=call.name,
                        content=content,
                        images=images,
                        is_error=is_error,
                        duration_ms=duration_ms,
                    )
                )
                yield {
                    "type": "tool_result",
                    "id": call.id,
                    "name": call.name,
                    "content": content,
                    "images": _image_dicts(images),
                    "is_error": is_error,
                    "duration_ms": duration_ms,
                }

        yield {"type": "notice", "text": f"Stopped after {self.config.max_steps} steps."}
        yield {"type": "done", "stop_reason": "max_steps"}


def _image_dicts(images: list[Image]) -> list[dict[str, str]]:
    return [{"media_type": i.media_type, "data": i.data} for i in images]
