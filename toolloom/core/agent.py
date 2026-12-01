"""The agent loop. Interface-agnostic: it yields plain-dict events.

Event types:
  user, text_delta, reasoning_delta, tool_call_delta, assistant, tool_start,
  tool_result, compaction, notice, error, title, done

An ``error`` event (a failed model call) carries ``message``, ``code`` (see
``ProviderError``), ``http_status`` and ``retryable``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager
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
WRAP_UP_PROMPT = (
    "[Step limit reached: no more tool calls will run. Reply now, without tools, with a "
    "progress report: what is done (with evidence), what remains, and how to continue.]"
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
        effort: str | None = None,
    ) -> None:
        self.session = session
        self.gateway = gateway
        self.hub = hub
        self.system_prompt = system_prompt
        self.model = model or session.meta.get("model") or gateway.default_model
        self.effort = effort  # reasoning effort level, None for the provider's default
        self.config = config or AgentConfig()
        self.context = ContextManager(session, gateway, context)
        self.approve = approve
        self._steering: list[Message] = []
        # True while the running turn will still read _steering before it ends.
        self._accepting_steering = False

    def steer(self, text: str, images: list[Image] | None = None) -> bool:
        """Queue a user message to be delivered at the next step of a running turn.

        Returns False (and queues nothing) when no turn can deliver it any more: no
        turn is running, or the running one is past its last step (ending, waiting
        for its title, failed, or writing its step-limit report). The caller should
        then send the text as a new turn once the current one has finished."""
        if not self._accepting_steering:
            return False
        self._steering.append(Message(role="user", content=text, images=list(images or [])))
        return True

    async def compact(self, focus: str | None = None) -> Event | None:
        window = await self.gateway.context_window(self.model)
        summary = await self.context.compact(self.model, window, focus=focus)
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
            async with aclosing(self._run(text, list(images or []))) as events:
                async for event in events:
                    if event["type"] == "done" and title_task is not None:
                        try:
                            title = await asyncio.wait_for(title_task, 15)
                        except (TimeoutError, Exception):  # noqa: BLE001
                            title = None
                        title_task = None
                        if title and self.session.meta.get("title_source") != "user":
                            self.session.update_meta(title=title, title_source="auto")
                            yield {"type": "title", "title": title}
                    yield event
        finally:
            if title_task is not None and not title_task.done():
                title_task.cancel()

    def _flush_steering(self) -> list[Event]:
        """Record the queued steering messages; return their events."""
        out = []
        while self._steering:
            note = self._steering.pop(0)
            self.session.append(note)
            out.append({
                "type": "user",
                "content": note.content,
                "images": _image_dicts(note.images),
                "steered": True,
            })
        return out

    async def _run(self, text: str, images: list[Image]) -> AsyncIterator[Event]:
        try:
            async with aclosing(self._turn(text, images)) as events:
                async for event in events:
                    yield event
        finally:
            self._accepting_steering = False

    async def _turn(self, text: str, images: list[Image]) -> AsyncIterator[Event]:
        # Steering an interrupted turn accepted but never delivered comes first: it was
        # written before this message.
        for event in self._flush_steering():
            yield event
        self.session.append(Message(role="user", content=text, images=images))
        self._accepting_steering = True
        # qualified ("bedrock:..."), so a resumed session keeps its backend even if the
        # default backend changes
        self.session.update_meta(model=self.gateway.qualify(self.model))
        yield {"type": "user", "content": text, "images": _image_dicts(images)}
        window = await self.gateway.context_window(self.model)
        continuations = 0
        overflow_retry = False

        for _step in range(self.config.max_steps):
            for event in self._flush_steering():
                yield event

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
            stream = self.gateway.stream(
                model=self.model,
                system=system,
                messages=view,
                tools=self.hub.tool_specs(),
                max_tokens=self.config.max_output_tokens,
                effort=self.effort,
            )
            try:
                async with _closing(stream):  # closes the HTTP stream however we leave
                    async for event in stream:
                        if isinstance(event, TextDelta):
                            partial.append(event.text)
                            yield {"type": "text_delta", "text": event.text}
                        elif isinstance(event, ReasoningDelta):
                            yield {"type": "reasoning_delta", "text": event.text}
                        elif isinstance(event, ToolCallDelta):
                            yield {"type": "tool_call_delta", "id": event.id, "name": event.name}
                        elif isinstance(event, Completion):
                            completion = event
            except (asyncio.CancelledError, GeneratorExit):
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
                        summary = await self.context.compact(self.model, window)
                    except Exception as inner:  # noqa: BLE001
                        for event in self._end_steering():
                            yield event
                        yield _error(exc, f"{exc} (compaction failed: {inner})")
                        yield {"type": "done", "stop_reason": "error"}
                        return
                    if summary:
                        yield {"type": "compaction", "summary": summary, "auto": True}
                        continue
                for event in self._end_steering():
                    yield event
                yield _error(exc)
                yield {"type": "done", "stop_reason": "error"}
                return

            if completion is None:
                for event in self._end_steering():
                    yield event
                yield _error(ProviderError(
                    "provider stream ended without a completion", retryable=True
                ))
                yield {"type": "done", "stop_reason": "error"}
                return

            message = completion.message
            self.session.append(message)
            answered: set[str] = set()
            # Everything after the append runs under the guard below, so the recorded
            # tool calls always get their results.
            try:
                if completion.usage.context_tokens:
                    self.context.calibrate(system, view, completion.usage.context_tokens)
                yield {
                    "type": "assistant",
                    "message": message.to_dict(),
                    "context_tokens": completion.usage.context_tokens,
                    "context_window": window,
                }
                for call in message.tool_calls:
                    yield {
                        "type": "tool_start",
                        "id": call.id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                    result = await self._call(call)
                    answered.add(call.id)
                    yield result
            except BaseException as exc:
                # Cancelled mid-call, the consumer closed this generator at a yield
                # (GeneratorExit), or a bug: every tool call still gets exactly one result.
                interrupted = (asyncio.CancelledError, GeneratorExit, KeyboardInterrupt)
                reason = (
                    "[interrupted by the user]" if isinstance(exc, interrupted)
                    else f"[not run: internal error ({type(exc).__name__})]"
                )
                for pending in message.tool_calls:
                    if pending.id not in answered:
                        self.session.append(
                            Message(
                                role="tool",
                                tool_call_id=pending.id,
                                name=pending.name,
                                content=reason,
                                is_error=True,
                            )
                        )
                raise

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
                self._accepting_steering = False  # no await since the check above
                yield {"type": "done", "stop_reason": completion.stop_reason}
                return

        # Steering accepted during the last step is recorded before the step-limit report.
        for event in self._end_steering():
            yield event
        yield {"type": "notice", "text": f"Stopped after {self.config.max_steps} steps."}
        async with aclosing(self._wrap_up()) as events:
            async for event in events:
                yield event
        yield {"type": "done", "stop_reason": "max_steps"}

    def _end_steering(self) -> list[Event]:
        """The turn takes no more steering: record what was already accepted (the
        model sees it on its next call) and refuse the rest."""
        self._accepting_steering = False
        return self._flush_steering()

    async def _wrap_up(self) -> AsyncIterator[Event]:
        """One last model call after the step limit, so the turn ends with a progress
        report instead of a dangling tool call. Tools stay declared (providers reject a
        history with tool calls but no tools); any call it makes is recorded, not run."""
        if self.config.max_steps < 1:
            return
        self.session.append(Message(role="user", content=WRAP_UP_PROMPT))
        try:
            completion = None
            stream = self.gateway.stream(
                model=self.model,
                system=self.system_prompt(),
                messages=self.context.view(),
                tools=self.hub.tool_specs(),
                max_tokens=self.config.max_output_tokens,
                effort=self.effort,
            )
            async with _closing(stream):
                async for event in stream:
                    if isinstance(event, TextDelta):
                        yield {"type": "text_delta", "text": event.text}
                    elif isinstance(event, Completion):
                        completion = event
        except ProviderError as exc:
            yield {"type": "notice", "text": f"Could not write a progress report: {exc}"}
            return
        if completion is None:
            return
        message = completion.message
        self.session.append(message)
        for call in message.tool_calls:
            self.session.append(
                Message(
                    role="tool", tool_call_id=call.id, name=call.name, is_error=True,
                    content="[not run: the step limit was reached]",
                )
            )
        yield {
            "type": "assistant",
            "message": message.to_dict(),
            "context_tokens": completion.usage.context_tokens,
            "context_window": await self.gateway.context_window(self.model),
        }

    async def _call(self, call: ToolCall) -> Event:
        """Run one tool call, record its result in the session and return the event."""
        started = time.monotonic()
        images: list[Image] = []
        try:
            if self.approve is not None and not await self.approve(call):
                output, is_error = "The user declined this tool call.", True
            else:
                result = await self.hub.call(call.name, call.arguments)
                output, is_error = result.text, result.is_error
                images = result.images
        except Exception as exc:  # noqa: BLE001 - surface to the model, never crash
            output, is_error = f"{type(exc).__name__}: {exc}", True
        duration_ms = int((time.monotonic() - started) * 1000)
        content = self.context.spill(output or ("(image)" if images else "(no output)"), call.id)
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
        return {
            "type": "tool_result",
            "id": call.id,
            "name": call.name,
            "content": content,
            "images": _image_dicts(images),
            "is_error": is_error,
            "duration_ms": duration_ms,
        }


@asynccontextmanager
async def _closing(iterator: Any) -> AsyncIterator[Any]:
    """Like contextlib.aclosing, for iterators that may not have aclose()."""
    try:
        yield iterator
    finally:
        close = getattr(iterator, "aclose", None)
        if close is not None:
            await close()


def _image_dicts(images: list[Image]) -> list[dict[str, str]]:
    return [{"media_type": i.media_type, "data": i.data} for i in images]


def _error(exc: ProviderError, message: str | None = None) -> dict[str, Any]:
    """An ``error`` event for a failed model call, classified for callers to act on."""
    return {
        "type": "error",
        "message": message or str(exc),
        "code": exc.code,
        "http_status": exc.status,
        "retryable": exc.retryable,
    }
