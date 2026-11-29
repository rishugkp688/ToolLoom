"""ToolLoom as a subagent: an MCP server whose tool runs a whole agent turn.

    toolloom agent-server -C /path/to/project [-m provider:model]

Any MCP client (Claude Code, Codex, or ToolLoom itself through Code Mode as
``mcp.<name>.delegate(...)``) can hand a task to a ToolLoom agent and get back a
compact report instead of every tool call. The full transcript stays in the normal
session store; ``transcript`` lets the caller look at the evidence when it needs to.

Nesting is bounded: each server runs at depth ``TOOLLOOM_DEPTH`` and exports depth+1
to everything it starts, so a ToolLoom subagent that calls its own subagent server
sees a deeper level. A server at ``TOOLLOOM_MAX_DEPTH`` (default 2) refuses work.
"""

from __future__ import annotations

import asyncio
import dataclasses
import os
from contextlib import aclosing
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import Context, FastMCP

from ..core.runtime import Runtime
from ..llm.types import check_effort
from ..tools.hub import WORKSPACE_META
from .render import describe_call, preview

DEFAULT_MAX_DEPTH = 2
MAX_LIVE = 8  # idle subagent sessions kept warm (their kernel state survives)

SUBAGENT_PROMPT = """\
You are running as a subagent: another agent delegated this task to you and will read
only your final message. Work autonomously; nobody can answer questions mid-task.
End with a short report:
- what you did and the outcome, with concrete evidence (test output, file:line, values);
- anything you could not do or verify, stated plainly.
Never claim success you did not check. Keep the report brief; your caller can inspect
your transcript if it needs detail."""

INSTRUCTIONS = """\
ToolLoom subagent. `delegate` hands a self-contained task to a ToolLoom coding agent
(its own model, Python kernel, skills and MCP servers, working in the given folder)
and returns its final report plus a session_id. Write the task like a brief for a
capable colleague with no context: goal, relevant files, constraints, how to verify,
and what to report. Pass session_id back to continue the same session (it keeps its
history and kernel state). `delegate_parallel` runs independent tasks at once. Use
`transcript` to check the evidence behind a report.
Parallel delegations in one folder can edit the same files; give them separate
folders or keep them read-only."""


def _depth() -> int:
    try:
        return int(os.environ.get("TOOLLOOM_DEPTH", "0"))
    except ValueError:
        return 0


def _max_depth() -> int:
    try:
        return int(os.environ.get("TOOLLOOM_MAX_DEPTH", str(DEFAULT_MAX_DEPTH)))
    except ValueError:
        return DEFAULT_MAX_DEPTH


def _caller_workspace(ctx: Context) -> Path | None:
    """The folder of the session that made this call, when the client says (ToolLoom
    sends it in the request's `_meta`; other clients don't)."""
    try:
        meta = ctx.request_context.meta
    except (AttributeError, LookupError, ValueError):
        return None
    value = (getattr(meta, "model_extra", None) or {}).get(WORKSPACE_META)
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() and path.is_dir() else None


def _report(final: str, sid: str, stop: str, stats: dict[str, Any]) -> str:
    status = {
        "end_turn": "completed",
        "stop_sequence": "completed",
        "max_steps": "stopped: step limit reached before the agent finished",
        "error": "failed: " + "; ".join(stats["errors"]) if stats["errors"] else "failed",
    }.get(stop, f"stopped: {stop}")
    tools = f"{stats['tool_calls']} tool calls"
    if stats["tool_errors"]:
        tools += f" ({stats['tool_errors']} failed)"
    lines = [
        final.strip() or "(the agent ended without a final message)",
        "",
        "---",
        f"session_id: {sid}",
        f"status: {status}",
        f"work: {stats['steps']} model steps, {tools}; "
        f"{stats['input_tokens']} in / {stats['output_tokens']} out tokens",
    ]
    if stats["files"]:
        lines.append("files written/edited: " + ", ".join(sorted(stats["files"])))
    return "\n".join(lines)


def _transcript(messages: list, tail: int, call_id: str | None) -> str:
    if call_id:
        for m in reversed(messages):
            if m.role == "tool" and m.tool_call_id == call_id:
                return m.content
        return f"No tool call {call_id!r} in this session."
    rows: list[str] = []
    pending: dict[str, int] = {}
    for m in messages:
        if m.role == "user":
            rows.append("user: " + preview(m.content, 3))
        elif m.role == "assistant":
            if m.content.strip():
                rows.append("assistant: " + preview(m.content, 3))
            for c in m.tool_calls:
                pending[c.id] = len(rows)
                rows.append(f"{c.name} [{c.id}]: {describe_call(c.name, c.arguments)}")
        elif m.role == "tool" and m.tool_call_id in pending:
            index = pending.pop(m.tool_call_id)
            if m.is_error:
                rows[index] += " [error]"
            lines = preview(m.content, 4).splitlines()
            rows[index] += "\n" + "\n".join("  │ " + line for line in lines)
    for index in pending.values():
        rows[index] += "\n  │ (no result)"
    shown = rows[-tail:] if tail > 0 else rows
    head = [f"… {len(rows) - len(shown)} earlier entries omitted"] if len(shown) < len(rows) else []
    return "\n".join(head + shown) or "(empty session)"


def create_agent_server(
    runtime: Runtime,
    workspace: Path,
    *,
    model: str | None = None,
    depth: int = 0,
    max_depth: int = DEFAULT_MAX_DEPTH,
) -> FastMCP:
    workspace = Path(workspace).resolve()
    extra = runtime.config.system_prompt_extra
    runtime.config.system_prompt_extra = (extra + "\n\n" if extra else "") + SUBAGENT_PROMPT
    server = FastMCP("toolloom", instructions=INSTRUCTIONS)
    used: dict[str, int] = {}  # session id -> last-use tick, to evict idle sessions
    tick = 0

    async def evict() -> None:
        idle = [s for s in runtime.live.values() if s.task is None or s.task.done()]
        idle.sort(key=lambda s: used.get(s.id, 0))
        for live in idle[: max(0, len(runtime.live) - MAX_LIVE)]:
            used.pop(live.id, None)
            await runtime.close_session(live.id)

    async def run_one(
        task: str,
        ctx: Context,
        session_id: str | None,
        workspace_dir: str | None,
        model_id: str | None,
        max_steps: int | None,
        effort: str | None = None,
        label: str = "",
    ) -> str:
        nonlocal tick
        if depth >= max_depth:
            raise ValueError(
                f"subagent depth limit reached ({depth}/{max_depth}); do the task yourself"
            )
        set_effort = bool(effort and effort.strip())  # "default" resets to the provider's
        effort = check_effort(effort)  # reject a bad level before opening a session
        live = runtime.live.get(session_id) if session_id else None
        if live is None:
            # Default to the caller's folder; the server's own is the fallback.
            ws = _caller_workspace(ctx) or workspace
            if workspace_dir and not session_id:
                ws = (ws / Path(workspace_dir).expanduser()).resolve()
                if not ws.is_dir():
                    raise ValueError(f"workspace_dir {ws} is not a folder")
            try:
                live = await runtime.open(session_id, workspace=ws, model=model_id or model)
            except (FileNotFoundError, KeyError) as exc:
                raise ValueError(f"unknown session_id {session_id!r}") from exc
        if live.task is not None and not live.task.done():
            raise ValueError(f"session {session_id} is already running a task")
        if model_id:
            live.set_model(model_id)
        if set_effort:
            live.set_effort(effort)
        base = runtime.config.agent
        live.agent.config = dataclasses.replace(base, max_steps=max_steps or base.max_steps)
        tick += 1
        used[live.id] = tick

        final, stop = "", "error"
        writes: dict[str, str] = {}
        stats: dict[str, Any] = {
            "steps": 0, "tool_calls": 0, "tool_errors": 0,
            "input_tokens": 0, "output_tokens": 0, "files": set(), "errors": [],
        }
        live.task = asyncio.current_task()
        try:
            async with aclosing(live.run(task)) as events:
                async for ev in events:
                    kind = ev["type"]
                    if kind == "assistant":
                        stats["steps"] += 1
                        msg = ev["message"]
                        usage = msg.get("usage") or {}
                        stats["input_tokens"] += sum(
                            usage.get(k, 0)
                            for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens")
                        )
                        stats["output_tokens"] += usage.get("output_tokens", 0)
                        if msg.get("content", "").strip():
                            final = msg["content"]
                    elif kind == "tool_start":
                        stats["tool_calls"] += 1
                        args = ev["arguments"]
                        if ev["name"] in ("write", "edit") and isinstance(args.get("path"), str):
                            writes[ev["id"]] = args["path"]
                        await ctx.report_progress(
                            stats["tool_calls"],
                            message=f"{label}{ev['name']}: {describe_call(ev['name'], args)}"[:200],
                        )
                    elif kind == "tool_result":
                        path = writes.pop(ev["id"], None)
                        if ev["is_error"]:
                            stats["tool_errors"] += 1
                        elif path is not None:
                            stats["files"].add(path)
                    elif kind == "error":
                        stats["errors"].append(ev["message"])
                    elif kind == "done":
                        stop = ev["stop_reason"]
        finally:
            live.agent.config = base
            live.task = None
            used[live.id] = tick
            await evict()
        return _report(final, live.id, stop, stats)

    @server.tool()
    async def delegate(
        task: str,
        ctx: Context,
        session_id: str | None = None,
        workspace_dir: str | None = None,
        model_id: str | None = None,
        max_steps: int | None = None,
        effort: str | None = None,
    ) -> str:
        """Run a ToolLoom agent on `task` and return its final report.

        task: a self-contained brief (goal, files, constraints, how to verify, what to report).
        session_id: continue an earlier delegation instead of starting fresh.
        workspace_dir: folder to work in, absolute or relative to the default folder
          (ignored when continuing a session). The default is the calling ToolLoom
          session's workspace, or else the folder this server was started in.
        model_id: model for this delegation, e.g. "provider:model" (default: server's).
        max_steps: cap on model steps for this delegation.
        effort: reasoning effort, one of low, medium, high, xhigh, max, or "default"
          (kept for later turns of the session). Lower is cheaper and faster.
        """
        return await run_one(task, ctx, session_id, workspace_dir, model_id, max_steps, effort)

    @server.tool()
    async def delegate_parallel(
        tasks: list[str],
        ctx: Context,
        workspace_dirs: list[str] | None = None,
        model_id: str | None = None,
        max_steps: int | None = None,
        effort: str | None = None,
    ) -> list[str]:
        """Run several independent tasks at once, each in a fresh session, and return
        a list of reports in task order (each has the same fields as `delegate`'s).
        workspace_dirs, if given, pairs one folder with each task; tasks sharing a
        folder must not edit the same files."""
        if depth >= max_depth:
            raise ValueError(
                f"subagent depth limit reached ({depth}/{max_depth}); do the tasks yourself"
            )
        if workspace_dirs is not None and len(workspace_dirs) != len(tasks):
            raise ValueError("workspace_dirs needs one entry per task")
        dirs = workspace_dirs or [None] * len(tasks)
        results = await asyncio.gather(
            *(
                run_one(t, ctx, None, d, model_id, max_steps, effort, label=f"[{i}] ")
                for i, (t, d) in enumerate(zip(tasks, dirs, strict=True), 1)
            ),
            return_exceptions=True,
        )
        reports = []
        for res in results:
            if isinstance(res, BaseException):
                if not isinstance(res, Exception):
                    raise res
                res = f"failed to start: {res}"
            reports.append(res)
        return reports

    @server.tool()
    async def transcript(session_id: str, tail: int = 30, call_id: str | None = None) -> str:
        """Show what a delegated session did: its messages and tool calls with short
        result previews (the last `tail` entries; 0 for all). Pass `call_id` (shown in
        brackets) to get its recorded output, including the file path for spilled output."""
        live = runtime.live.get(session_id)
        try:
            session = live.session if live else runtime.store.load(session_id)
        except (FileNotFoundError, KeyError) as exc:
            raise ValueError(f"unknown session_id {session_id!r}") from exc
        return _transcript(session.messages, tail, call_id)

    return server


def run_agent_server(config, workspace: Path, model: str | None = None) -> None:
    """Serve over stdio until the client disconnects."""
    import anyio

    depth, max_depth = _depth(), _max_depth()
    os.environ["TOOLLOOM_DEPTH"] = str(depth + 1)  # inherited by kernels and MCP servers
    config.agent.auto_title = False  # titles come from the task text; save the calls

    async def main() -> None:
        runtime = Runtime(config)
        server = create_agent_server(
            runtime, workspace, model=model, depth=depth, max_depth=max_depth
        )
        try:
            await server.run_stdio_async()
        finally:
            await runtime.aclose()

    anyio.run(main)
