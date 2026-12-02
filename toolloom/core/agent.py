"""The agent loop. Interface-agnostic: it yields plain-dict events.

Event types:
  user, text_delta, reasoning_delta, tool_call_delta, assistant, tool_start,
  tool_result, compaction, checkpoint, notice, error, title, done

An ``error`` event (a failed model call) carries ``message``, ``code`` (see
``ProviderError``), ``http_status`` and ``retryable``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager, suppress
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
from .checkpoints import Checkpoints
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
        checkpoints: Checkpoints | None = None,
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
        # Snapshots the workspace before and after each turn, so it can be undone.
        self.checkpoints = checkpoints
        self._turn_id: str | None = None  # the running turn's user message
        self._before: asyncio.Task | None = None  # its "before" snapshot, while taken
        # Returns a session also running a turn in this workspace, if any.
        self.concurrent: Callable[[], str | None] | None = None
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
                    if event["type"] == "done":
                        for extra in await self._snapshot_after():
                            yield extra
                    yield event
        finally:
            self._accepting_steering = False
            task, self._before = self._before, None
            if task is not None and not task.done():  # interrupted while snapshotting
                task.add_done_callback(lambda t: t.cancelled() or t.exception())
            elif task is not None and not task.cancelled() and task.exception() is None:
                # Stopped before its first tool ran: keep the start of the turn, so it
                # (and the turns before it) can still be undone.
                with suppress(Exception):  # never mask why the turn stopped
                    self._record_before(*task.result())

    # -- checkpoints -------------------------------------------------------------------

    def _start_before(self) -> None:
        """Snapshot the workspace while the model writes its first reply; the snapshot
        is waited for before any tool runs (``_settle_before``)."""
        cp, turn = self.checkpoints, self._turn_id
        if cp is None or turn is None or cp.disabled:
            return
        def take() -> tuple[str | None, str | None]:
            commit = cp.snapshot(self.session.id, f"before {turn}")
            try:  # only informational: it must never cost the turn its checkpoint
                shared = self.concurrent() if self.concurrent else None
            except Exception:  # noqa: BLE001
                shared = None
            return commit, shared

        self._before = asyncio.ensure_future(asyncio.to_thread(take))

    async def _settle_before(self) -> list[Event]:
        task, self._before = self._before, None
        if task is None:
            return []
        try:
            commit, shared = await task
        except Exception as exc:  # noqa: BLE001 - a checkpoint bug must not end the turn
            commit = shared = None
            if self.checkpoints is not None:
                self.checkpoints.error = f"{type(exc).__name__}: {exc}"
        self._record_before(commit, shared)
        return self._checkpoint_notice()

    def _record_before(self, commit: str | None, shared: str | None) -> None:
        if commit:
            entry = {"type": "checkpoint", "turn": self._turn_id, "phase": "before",
                     "commit": commit}
            if shared:
                entry["shared"] = shared
            self.session.add_checkpoint(entry)

    async def _snapshot_after(self) -> list[Event]:
        """The turn's "after" snapshot, and a ``checkpoint`` event with what it changed."""
        out = await self._settle_before()
        cp, turn = self.checkpoints, self._turn_id
        before = next((e["commit"] for e in reversed(self.session.checkpoints)
                       if e.get("turn") == turn and e.get("phase") == "before"), None)
        if cp is None or turn is None or before is None:
            return out
        commit = await asyncio.to_thread(cp.snapshot, self.session.id, f"after {turn}")
        if commit is None:
            return out + self._checkpoint_notice()
        self.session.add_checkpoint(
            {"type": "checkpoint", "turn": turn, "phase": "after", "commit": commit}
        )
        try:
            files = sorted(await asyncio.to_thread(cp.changed, before, commit))
        except Exception:  # noqa: BLE001 - only informational
            files = []
        out.append({"type": "checkpoint", "turn": turn, "commit": commit, "files": files})
        return out

    def _checkpoint_notice(self) -> list[Event]:
        text = self.checkpoints.notice() if self.checkpoints else None
        return [{"type": "notice", "text": text}] if text else []

    async def _turn(self, text: str, images: list[Image]) -> AsyncIterator[Event]:
        # Steering an interrupted turn accepted but never delivered comes first: it was
        # written before this message.
        for event in self._flush_steering():
            yield event
        index = self.session.append(Message(role="user", content=text, images=images), turn=True)
        self._turn_id = self.session.ids[index]
        self._start_before()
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
            try:
                stream = self.gateway.stream(
                    model=self.model,
                    system=system,
                    messages=view,
                    tools=self.hub.tool_specs(),
                    max_tokens=self.config.max_output_tokens,
                    effort=self.effort,
                )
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
                self._keep_partial(partial, "interrupted")
                raise
            except Exception as exc:
                # The user saw the text streamed so far: the transcript keeps it too.
                self._keep_partial(partial, "error")
                if not isinstance(exc, ProviderError):
                    raise  # a bug (in an adapter, say): interfaces report it as internal
                if exc.is_context_overflow and not overflow_retry and not partial:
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

            overflow_retry = False  # a later overflow in a long turn gets its own retry
            message = completion.message
            at = self.session.append(message)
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
                    for event in await self._settle_before():  # files as they were
                        yield event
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
                # A result recorded just before the failure counts too: exactly one each.
                answered |= {m.tool_call_id for m in self.session.messages[at + 1:]
                             if m.role == "tool"}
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
        # step_limit: the model call that follows is the wrap-up report, not a step.
        yield {"type": "notice", "text": f"Stopped after {self.config.max_steps} steps.",
               "step_limit": True}
        async with aclosing(self._wrap_up()) as events:
            async for event in events:
                yield event
        yield {"type": "done", "stop_reason": "max_steps"}

    def _keep_partial(self, partial: list[str], stop_reason: str) -> None:
        """Record the reply text streamed before the model call ended early."""
        if partial:
            self.session.append(
                Message(role="assistant", content="".join(partial), stop_reason=stop_reason,
                        model=self.model)
            )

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
