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
import re
from contextlib import aclosing
from pathlib import Path
from typing import Any

from mcp import types
from mcp.server.fastmcp import Context, FastMCP

from ..core.runtime import Runtime
from ..llm.types import check_effort
from ..tools.hub import WORKSPACE_META
from .render import describe_call, preview

DEFAULT_MAX_DEPTH = 2
MAX_LIVE = 8  # idle subagent sessions kept warm (their kernel state survives)
MAX_COMMANDS = 20  # python runs listed in a report (the transcript has all)
MAX_SCAN = 20_000  # files compared before/after a run to find changes made from python
SKIP_DIRS = {
    ".git", ".hg", ".svn", ".toolloom", "node_modules", ".venv", "venv", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".next", ".cache",
}

SUBAGENT_PROMPT = """\
You are running as a subagent: another agent delegated this task to you and will read
only your final message. Work autonomously; nobody can answer questions mid-task.
End with a short report:
- what you did and the outcome, with concrete evidence (test output, file:line, values);
- anything you could not do or verify, stated plainly.
Never claim success you did not check. Keep the report brief; your caller can inspect
your transcript if it needs detail.
Finish with one last line, exactly `OUTCOME: done` if the goal was fully achieved, or
`OUTCOME: blocked: <reason in one line>` if it was not (contradictory requirements,
missing access, a decision only the caller can make)."""

INSTRUCTIONS = """\
ToolLoom subagent: `delegate` runs a coding agent on a self-contained task and returns
its report, status and session_id. A delegation can take minutes: from a ToolLoom
`python` cell, pass a long timeout (e.g. timeout=1800) or the cell's limit cancels it.
Write the task like a brief for a capable colleague with no context: goal, relevant
files, constraints, how to verify, and what to report. Pass session_id back to
continue the same session (it keeps its history and kernel state). `delegate_parallel`
runs independent tasks at once. Use `transcript` to check the evidence behind a report.
A failed delegation is an error result whose error.hint says what to fix before retrying.
Status "blocked" means the agent finished but says the goal wasn't met; `blocker` says why.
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


def _snapshot(root: Path) -> dict[str, int] | None:
    """{relative path: mtime_ns} for the workspace, or None if it has too many files to
    compare (then only write/edit calls are reported)."""
    out: dict[str, int] = {}
    stack = [root]
    while stack:
        folder = stack.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in SKIP_DIRS:
                        stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    rel = os.path.relpath(entry.path, root).replace(os.sep, "/")
                    out[rel] = entry.stat().st_mtime_ns
            except OSError:
                continue
            if len(out) > MAX_SCAN:
                return None
    return out


def _diff(before: dict[str, int] | None, after: dict[str, int] | None) -> tuple[set, set]:
    """(created or modified, deleted) between two snapshots."""
    if before is None or after is None:
        return set(), set()
    changed = {p for p, t in after.items() if before.get(p) != t}
    return changed, set(before) - set(after)


@dataclasses.dataclass(eq=False)
class _Run:
    """One delegation in progress: the files it changed, and the delegations that ran
    at the same time (a folder diff alone can't tell their changes apart)."""

    claims: set[str] = dataclasses.field(default_factory=set)
    peers: list[_Run] = dataclasses.field(default_factory=list)


def _absolute(path: str, workspace: Path) -> str:
    return os.path.normpath(workspace / Path(path).expanduser())


def _shown_path(path: str, workspace: Path) -> str:
    """A written file as the caller can use it: relative when it's in the workspace."""
    target = Path(path).expanduser()
    if not target.is_absolute():
        return Path(os.path.normpath(path)).as_posix()
    try:
        return target.resolve().relative_to(workspace.resolve()).as_posix()
    except ValueError:
        return path


def _error(
    stage: str,
    code: str,
    message: str,
    hint: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    http_status: int | None = None,
    retryable: bool = False,
) -> dict[str, Any]:
    """The `error` field of a failed outcome; every failure has the same keys."""
    return {
        "stage": stage,  # start | model_call | agent
        "provider": provider,
        "model": model,
        "code": code,
        "http_status": http_status,
        "retryable": retryable,
        "message": message,
        "hint": hint,
    }


def _hint(
    error: dict[str, Any], provider: str, model: str, spec: dict[str, Any], default: str = ""
) -> str:
    """A concrete next step for a failed delegation (what to fix, and whether to retry)."""
    code = error.get("code")
    if code == "auth" and spec.get("type") == "bedrock":
        return (
            f"{provider} (Amazon Bedrock) rejected the AWS credentials. Bedrock uses the "
            "AWS credential chain, not an API key: run `aws sso login` (for an SSO "
            "profile), or set AWS_PROFILE and AWS_REGION (or AWS access keys) in the agent "
            "server's environment, then restart it; or pass a model_id on another "
            "provider. Retrying with the same credentials will fail again."
        )
    if code == "auth":
        env = spec.get("api_key_env")
        if not spec.get("api_key") and env and not os.environ.get(env):
            where = f"{env} is not set in the agent server's environment"
        else:
            where = "the configured key was refused"
        source = (
            f"Set {env} (in ~/.toolloom/.env, the ToolLoom checkout's .env, or the MCP "
            "client's env for this server)"
            if env
            else f"Set providers.{provider}.api_key in ~/.toolloom/config.json"
        )
        return (
            f"{provider} rejected the credentials ({where}). {source} and restart the "
            "agent server, or pass a model_id on another provider. Retrying with the same "
            "credentials will fail again."
        )
    if code == "rate_limit":
        return f"{provider} is rate limiting; wait and retry, or pass a model_id elsewhere."
    if code == "not_found":
        return (
            f"{provider} does not serve model {model!r}. Pass a model_id it serves, as "
            "\"model\" (default provider) or \"provider:model\", or omit model_id to "
            f"use the server's default ({default})."
        )
    if code == "context_overflow":
        return "The context is full; retry without session_id with a narrower task."
    if code in ("server", "connection"):
        return (
            f"{provider} is unavailable or unreachable; retry later (pass session_id to "
            "keep the history)."
        )
    if code == "bad_request":
        return f"{provider} refused the request; check model_id and effort for {model!r}."
    return "See the transcript for details."


_VERDICT = re.compile(r"^[*_`\s]*OUTCOME\s*:[*_`\s]*(done|blocked)\b[*_`\s:.\-—]*(.*?)[*_`\s]*$",
                      re.IGNORECASE)


def _verdict(final: str) -> tuple[str, str | None, str | None]:
    """Split the agent's closing `OUTCOME:` line off its report: (report, verdict, reason)."""
    lines = final.rstrip().splitlines()
    if lines and (m := _VERDICT.match(lines[-1])):
        return "\n".join(lines[:-1]), m[1].lower(), m[2].strip() or None
    return final, None, None


def _outcome(final: str, sid: str, stop: str, stats: dict[str, Any]) -> dict[str, Any]:
    """The structured result of one delegation."""
    final, verdict, reason = _verdict(final)
    blocker = None
    if stop in ("end_turn", "stop_sequence"):
        status = "completed"
        if verdict == "blocked":
            status, blocker = "blocked", reason or "the agent reported it could not finish"
    elif stop == "error":
        status = "failed"
    else:
        status = "stopped"
    return {
        "status": status,  # completed | blocked (goal not met) | stopped (e.g. step limit) | failed
        "stop_reason": stop,
        "blocker": blocker,
        "session_id": sid,
        "report": final.strip(),
        "error": stats["error"] if status == "failed" else None,
        "files_changed": sorted(stats["files"]),
        "files_deleted": sorted(stats["deleted"]),
        "commands": stats["commands"][-MAX_COMMANDS:],
        "work": {
            k: stats[k]
            for k in ("steps", "tool_calls", "tool_errors", "input_tokens", "output_tokens")
        },
    }


def _report(out: dict[str, Any]) -> str:
    """The outcome as text, for clients that read only the content."""
    status = {
        "completed": "completed",
        "blocked": f"blocked: {out['blocker']}",
        "stopped": f"stopped: {out['stop_reason']}",
        "failed": "failed",
    }[out["status"]]
    if out["stop_reason"] == "max_steps":
        status = "stopped: step limit reached before the agent finished"
    work = out["work"]
    tools = f"{work['tool_calls']} tool calls"
    if work["tool_errors"]:
        tools += f" ({work['tool_errors']} failed)"
    lines = [
        out["report"] or "(the agent ended without a final message)",
        "",
        "---",
        f"session_id: {out['session_id']}",
        f"status: {status}",
    ]
    if err := out["error"]:
        lines.append(
            f"error: {err['code']} at {err['stage']} ("
            + (f"{err['provider']}:{err['model']}, " if err["provider"] else "")
            + (f"HTTP {err['http_status']}, " if err["http_status"] else "")
            + f"retryable: {'yes' if err['retryable'] else 'no'}): {err['message']}"
        )
        lines.append(f"next step: {err['hint']}")
    lines.append(
        f"work: {work['steps']} model steps, {tools}; "
        f"{work['input_tokens']} in / {work['output_tokens']} out tokens"
    )
    if out["files_changed"]:
        lines.append("files created/modified: " + ", ".join(out["files_changed"]))
    if out["files_deleted"]:
        lines.append("files deleted: " + ", ".join(out["files_deleted"]))
    if out["commands"]:
        lines.append("commands run (transcript call_id gives the output):")
        lines += [
            f"  [{c['call_id']}] {'ok' if c['ok'] else 'error'}: {c['summary']}"
            for c in out["commands"]
        ]
    return "\n".join(lines)


def _result(out: dict[str, Any]) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=_report(out))],
        structuredContent=out,
        isError=out["status"] == "failed",
    )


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
    default_model = model or runtime.gateway.default_model
    server = FastMCP(
        "toolloom",
        instructions=INSTRUCTIONS
        + f"\nDefaults: model {default_model}; workspace {workspace} (relative "
        "workspace_dir values resolve against it).",
    )
    active: list[_Run] = []  # delegations in progress, to keep their file changes apart
    used: dict[str, int] = {}  # session id -> last-use tick, to evict idle sessions
    tick = 0

    async def evict() -> None:
        # Only sessions a delegation has used: one that's still being opened isn't in
        # `used` yet, and closing it would leave that delegation without tools.
        idle = [s for s in runtime.live.values()
                if s.id in used and (s.task is None or s.task.done())]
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
    ) -> dict[str, Any]:
        nonlocal tick
        if depth >= max_depth:
            raise ValueError(
                f"subagent depth limit reached ({depth}/{max_depth}); do the task yourself"
            )
        set_effort = bool(effort and effort.strip())  # "default" resets to the provider's
        effort = check_effort(effort)  # reject a bad level before opening a session
        live = runtime.live.get(session_id) if session_id else None
        opened = live is None  # this call opened it, so closes it again if it can't run
        if live is None:
            # Default to the caller's folder; the server's own is the fallback.
            ws = _caller_workspace(ctx) or workspace
            if workspace_dir and not session_id:
                ws = (ws / Path(workspace_dir).expanduser()).resolve()
                if not ws.is_dir():
                    raise ValueError(f"workspace_dir {ws} is not a folder")
            # A resumed session keeps its own model unless model_id says otherwise; the
            # server's default is only for new sessions.
            want = model_id if session_id else model_id or model
            try:
                live = await runtime.open(session_id, workspace=ws, model=want)
            except (FileNotFoundError, KeyError) as exc:
                raise ValueError(f"unknown session_id {session_id!r}") from exc
        if live.task is not None and not live.task.done():
            raise ValueError(f"session {session_id} is already running a task")
        if live.external:
            if opened:  # don't keep a session open (past MAX_LIVE) that can't run here
                await runtime.close_session(live.id)
            raise ValueError(
                f"session {session_id} is running in another ToolLoom process (e.g. the web "
                "UI); wait for it to finish or start a new session"
            )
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
        runs: dict[str, dict[str, Any]] = {}
        stats: dict[str, Any] = {
            "steps": 0, "tool_calls": 0, "tool_errors": 0, "input_tokens": 0,
            "output_tokens": 0, "files": set(), "deleted": set(), "commands": [],
            "error": None,
        }
        live.task = asyncio.current_task()
        me = _Run()
        for other in active:
            other.peers.append(me)
            me.peers.append(other)
        active.append(me)
        before: dict[str, int] | None = None
        try:
            before = await asyncio.to_thread(_snapshot, live.workspace)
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
                        elif ev["name"] == "python":
                            runs[ev["id"]] = {
                                "call_id": ev["id"],
                                "summary": describe_call("python", args),
                                "ok": False,
                            }
                        await ctx.report_progress(
                            stats["tool_calls"],
                            message=f"{label}{ev['name']}: {describe_call(ev['name'], args)}"[:200],
                        )
                    elif kind == "tool_result":
                        path = writes.pop(ev["id"], None)
                        if (run := runs.pop(ev["id"], None)) is not None:
                            run["ok"] = not ev["is_error"]
                            stats["commands"].append(run)
                        if ev["is_error"]:
                            stats["tool_errors"] += 1
                        elif path is not None:
                            stats["files"].add(_shown_path(path, live.workspace))
                            me.claims.add(_absolute(path, live.workspace))
                    elif kind == "error":
                        provider, model_name = runtime.gateway.resolve(live.agent.model)
                        spec = runtime.config.providers.get(provider.name, {})
                        err = _error(
                            "model_call", ev.get("code") or "provider", ev["message"], "",
                            provider=provider.name, model=model_name,
                            http_status=ev.get("http_status"),
                            retryable=bool(ev.get("retryable")),
                        )
                        err["hint"] = _hint(err, provider.name, model_name, spec, default_model)
                        stats["error"] = err
                    elif kind == "done":
                        stop = ev["stop_reason"]
        except Exception as exc:  # noqa: BLE001 - a bug or a non-provider failure
            stop = "error"
            stats["error"] = _error(
                "agent", "internal", f"{type(exc).__name__}: {exc}",
                "ToolLoom failed inside the agent loop; the transcript shows how far it got. "
                "Retrying may not help.",
            )
        finally:
            live.agent.config = base
            live.task = None
            used[live.id] = tick
            active.remove(me)
            await evict()
        # Files changed by any means (python, sh(), a script), not only write/edit,
        # minus what delegations running at the same time claimed as theirs.
        changed, deleted = _diff(before, await asyncio.to_thread(_snapshot, live.workspace))
        theirs = set().union(*(p.claims for p in me.peers)) - me.claims
        changed = {p for p in changed if _absolute(p, live.workspace) not in theirs}
        deleted = {p for p in deleted if _absolute(p, live.workspace) not in theirs}
        me.claims |= {_absolute(p, live.workspace) for p in changed | deleted}
        stats["files"] = (stats["files"] | changed) - deleted
        stats["deleted"] = deleted
        return _outcome(final, live.id, stop, stats)

    @server.tool()
    async def delegate(
        task: str,
        ctx: Context,
        session_id: str | None = None,
        workspace_dir: str | None = None,
        model_id: str | None = None,
        max_steps: int | None = None,
        effort: str | None = None,
    ) -> types.CallToolResult:
        """Run a ToolLoom agent on `task` and return its final report.

        The result is the report as text plus a structured outcome: status (completed,
        blocked, stopped, failed), stop_reason, blocker (why the goal wasn't met, when
        blocked), session_id, report, files_changed, commands (each
        python run with its call_id and ok flag), work counts, and on failure error
        {stage, provider, model, code, http_status, retryable, message, hint}. A failed
        delegation is an error result; follow error.hint before retrying.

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
        return _result(
            await run_one(task, ctx, session_id, workspace_dir, model_id, max_steps, effort)
        )

    @server.tool()
    async def delegate_parallel(
        tasks: list[str],
        ctx: Context,
        workspace_dirs: list[str] | None = None,
        model_id: str | None = None,
        max_steps: int | None = None,
        effort: str | None = None,
    ) -> types.CallToolResult:
        """Run several independent tasks at once, each in a fresh session, and return
        their outcomes in task order (one text report each, and a structured list with
        the same fields as `delegate`'s; check each status, since one task failing
        doesn't fail the call). workspace_dirs, if given, pairs one folder with each
        task; tasks sharing a folder must not edit the same files."""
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
        outcomes: list[dict[str, Any]] = []
        texts: list[types.TextContent] = []
        for res in results:
            if isinstance(res, BaseException):
                if not isinstance(res, Exception):
                    raise res
                res = {
                    "status": "failed", "stop_reason": "error", "blocker": None,
                    "session_id": None, "report": "", "files_changed": [],
                    "files_deleted": [], "commands": [], "work": None,
                    "error": _error("start", "invalid_request", str(res),
                                    "Fix the request and retry."),
                }
                text = f"failed to start: {res['error']['message']}"
            else:
                text = _report(res)
            outcomes.append(res)
            texts.append(types.TextContent(type="text", text=text))
        return types.CallToolResult(content=texts, structuredContent={"result": outcomes})

    @server.tool(structured_output=False)
    async def transcript(session_id: str, tail: int = 30, call_id: str | None = None) -> str:
        """Show what a delegated session did: its messages and tool calls with short
        result previews (the last `tail` entries; 0 for all). Pass `call_id` (shown in
        brackets) to get its recorded output, including the file path for spilled output."""
        live = runtime.live.get(session_id)
        try:
            # Read only: the session may be running in another ToolLoom process.
            session = live.session if live else runtime.store.load(session_id, repair=False)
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
