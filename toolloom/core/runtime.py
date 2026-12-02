"""Runtime: wires config → gateway, MCP servers, kernel, sessions → agents.

Interfaces (CLI, web, anything else) only talk to this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import aclosing, asynccontextmanager, suppress
from dataclasses import fields
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from ..config import Config, _read_json
from ..llm.gateway import Gateway, build_provider
from ..llm.types import Message, check_effort
from ..tools.builtin import create_server
from ..tools.hub import Connection, ServerSpec, ToolHub
from ..tools.kernel import Kernel
from .agent import Agent, Approver, _image_dicts
from .checkpoints import (
    Change,
    CheckpointError,
    Checkpoints,
    active_restores,
    redoable,
    turn_commits,
)
from .prompt import (
    build_system_prompt,
    discover_skills,
    discover_toolbox,
    skill_dirs,
    toolbox_dirs,
)
from .session import Session, SessionBusy, SessionStore, Turn

log = logging.getLogger("toolloom")


class RewindError(ValueError):
    """An undo, redo or rewind that can't be done (the message says why)."""


# Notes for the model, recorded as user messages after an undo, redo or rewind.
REWIND_NOTE = (
    "[ToolLoom: the user rewound the conversation to this point; what came after it was "
    "set aside. {files} The Python kernel kept running, so its variables, imports and "
    "bg() jobs may come from the part that was set aside.]"
)
UNDO_NOTE = (
    "[ToolLoom: the user undid the file changes made since their request \"{request}\". "
    "These files are back to how they were before it: {paths}. The conversation above is "
    "unchanged, so don't assume those changes are still in place.]"
)
REDO_NOTE = "[ToolLoom: the user re-applied the file changes they had undone: {paths}.]"


def _paths(changes: list[Change], limit: int = 20) -> str:
    names = [c.path for c in changes]
    more = f" and {len(names) - limit} more" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


def build_gateway(config: Config) -> Gateway:
    providers = {}
    for name, spec in config.providers.items():
        try:
            providers[name] = build_provider(name, spec)
        except (KeyError, ValueError) as exc:
            log.warning("skipping provider %s: %s", name, exc)
    return Gateway(
        providers,
        default_provider=config.default_provider,
        default_model=config.model,
        context_windows=config.context_windows,
    )


class AgentSession:
    """A live session: transcript + its own kernel + tool hub + agent."""

    def __init__(
        self, runtime: Runtime, session: Session, hub: ToolHub, kernel: Kernel, model: str | None
    ):
        self.runtime = runtime
        self.session = session
        self.hub = hub
        self.kernel = kernel
        self.agent = Agent(
            session=session,
            gateway=runtime.gateway,
            hub=hub,
            system_prompt=self.system_prompt,
            model=model,
            config=runtime.config.agent,
            context=runtime.config.context,
            effort=session.meta.get("effort"),
            checkpoints=runtime.checkpoints_for(session.workspace),
        )
        # Another session working in the same folder during a turn: its changes would
        # be counted as this turn's, so the checkpoint records it (undo warns).
        self.agent.concurrent = lambda: runtime.running_in(self.workspace, exclude=self.id)
        self.task: asyncio.Task | None = None

    @property
    def checkpoints(self) -> Checkpoints | None:
        return self.agent.checkpoints

    @property
    def id(self) -> str:
        return self.session.id

    @property
    def workspace(self) -> Path:
        return self.session.workspace

    def skills(self):
        return discover_skills(skill_dirs(self.workspace, self.runtime.config.home))

    def toolbox(self):
        return discover_toolbox(toolbox_dirs(self.workspace, self.runtime.config.home))

    def system_prompt(self) -> str:
        return build_system_prompt(
            workspace=self.workspace,
            home=self.runtime.config.home,
            tool_guidance=self.hub.instructions(),
            code_api=self.hub.code_api_doc(),
            skills=self.skills(),
            toolbox=self.toolbox(),
            extra=self.runtime.config.system_prompt_extra,
            base=self.runtime.base_prompt(),
            python=self.kernel.python,
        )

    def set_model(self, model: str) -> None:
        self.agent.model = model
        self.session.update_meta(model=self.runtime.gateway.qualify(model))

    def effort_info(self) -> dict[str, Any]:
        """The levels the current model accepts and the one actually sent."""
        caps = self.runtime.gateway.capabilities(self.agent.model)
        return {"efforts": list(caps.efforts), "effective_effort": caps.clamp(self.agent.effort)}

    def set_effort(self, effort: str | None) -> str | None:
        """Set the reasoning effort for the next model calls (None: provider default)."""
        effort = check_effort(effort)  # raises ValueError for an unknown level
        self.agent.effort = effort
        self.session.update_meta(effort=effort)
        return effort

    @property
    def running(self) -> bool:
        """Running a turn in this process."""
        return self.task is not None and not self.task.done()

    @property
    def external(self) -> bool:
        """Running a turn in another process (e.g. a subagent server started by Codex);
        this copy is then read-only."""
        return not self.running and self.runtime.store.busy(self.id)

    def refresh(self) -> None:
        """Catch up with turns another process appended since this copy was read."""
        if not self.running and self.session.stale():
            self.runtime.store.reload(self.session)

    async def run(self, text: str, images=None):
        """Run one turn, holding the session's lock so no other process writes it."""
        lock = self.runtime.store.claim(self.id)
        if lock is None:
            raise SessionBusy(self.id)
        try:
            # Now that no other process can write it: catch up and close what a
            # crashed run left open (a tool call without a result).
            self.runtime.store.repair(self.session)
            async with aclosing(self.agent.run(text, images)) as events:
                async for event in events:
                    yield event
        finally:
            lock.release()

    async def compact(self, focus: str | None = None):
        """Compact the context now, holding the session's lock like a turn does."""
        lock = self.runtime.store.claim(self.id)
        if lock is None:
            raise SessionBusy(self.id)
        try:
            self.runtime.store.repair(self.session)
            return await self.agent.compact(focus)
        finally:
            lock.release()

    # -- undo, redo and rewind ---------------------------------------------------------

    def turns(self) -> list[dict[str, Any]]:
        """The turns of the active branch, oldest first: where a rewind can go."""
        entries = self.session.checkpoints
        commits = turn_commits(entries)
        undone = {t for r in active_restores(entries) for t in r.get("turns", [])}
        return [
            {"id": t.id, "index": t.index, "content": t.message.content,
             "images": len(t.message.images),
             "checkpoint": "before" in commits.get(t.id, {}), "undone": t.id in undone}
            for t in self.session.turns()
        ]

    async def rewind(
        self, turn_id: str, *, conversation: bool = True, files: bool = True,
        preview: bool = False, expect: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Go back to just before the user message ``turn_id``: the conversation (its
        later messages are set aside on another branch), the files (each file the agent
        changed since is put back), or both. Returns that message's ``text`` and
        ``images`` (to edit and send again), the file ``changes``, ``drift`` (changed
        files that were also edited since the agent's last change), ``warnings`` and
        ``failed`` (paths that couldn't be put back). ``preview``: only report what
        would happen. ``expect``: the ``changes`` a preview showed; if the files have
        changed since, nothing is done and RewindError says so."""
        if not (conversation or files):
            raise RewindError("nothing to rewind: choose the conversation, the files or both")
        return await self._restore_op("rewind", turn_id=turn_id, conversation=conversation,
                                      files=files, preview=preview, expect=expect)

    async def undo(self, *, preview: bool = False,
                   expect: list[dict] | None = None) -> dict[str, Any]:
        """Put back the files of the latest turn that changed files and isn't undone.
        The conversation stays, with a note telling the model."""
        return await self._restore_op("undo", preview=preview, expect=expect)

    async def redo(self, *, preview: bool = False,
                   expect: list[dict] | None = None) -> dict[str, Any]:
        """Revert the latest undo or file rewind, if no turn has run since."""
        return await self._restore_op("redo", preview=preview, expect=expect)

    async def _restore_op(
        self, kind: str, *, turn_id: str | None = None, conversation: bool = False,
        files: bool = True, preview: bool, expect: list[dict] | None,
    ) -> dict[str, Any]:
        async with self._claimed(files=files):
            # Decide from the session as it is now that we hold its lock: another
            # process may have run a turn or rewound since this copy was read.
            result: dict[str, Any] = {"changes": [], "drift": [], "warnings": [],
                                      "failed": [], "applied": False}
            turn = entry = None
            if kind == "rewind":
                turn = next((t for t in self.session.turns() if t.id == turn_id), None)
                if turn is None:
                    raise RewindError("no such turn on this conversation's branch")
                result["text"] = turn.message.content
                result["images"] = _image_dicts(turn.message.images)
            elif kind == "redo":
                entry = redoable(self.session.checkpoints)
                if entry is None:
                    raise RewindError("nothing to redo")
            apply = files and not preview
            plan = None
            reason = self._no_checkpoints()
            if reason and (kind != "rewind" or not conversation):
                raise RewindError(reason)
            if reason:
                result["warnings"].append(reason)
            else:
                try:
                    plan = await asyncio.to_thread(
                        self._files_sync, kind, turn, entry, apply=apply, expect=expect)
                except RewindError as exc:
                    if kind != "rewind" or not conversation or files:
                        raise
                    result["warnings"].append(str(exc))  # a conversation-only rewind goes on
            if plan is not None:
                turn = plan.get("turn", turn)
                result["warnings"] += plan["warnings"]
                result["changes"] = [c.__dict__ for c in plan["changes"]]
                result["drift"], result["failed"] = plan["drift"], plan["failed"]
                if kind == "rewind" and plan["target"] is None and files and not conversation:
                    raise RewindError(result["warnings"][-1])
            if preview:
                return result
            restored = bool(plan and plan.get("applied"))
            if restored:
                self._record_restore(plan, redo=entry["id"] if entry else None)
            done = [c for c in plan["changes"] if c.path not in plan["failed_paths"]] \
                if restored else []
            if kind == "rewind" and conversation:
                self.session.move_head(self.session.node_parent(turn.id), "rewind")
                self.agent._steering.clear()  # steering was meant for the set-aside part
                if restored:
                    state = "Files the agent changed after this point were put back as they were."
                elif plan is not None and plan["changes"]:
                    state = ("Files were NOT put back: they still have the changes made after "
                             f"this point ({_paths(plan['changes'])}).")
                elif plan is not None and plan["target"] is not None:
                    state = "No files were changed after this point."
                else:
                    state = "Files were not put back, and may have changed after this point."
                self._note(REWIND_NOTE.format(files=state))
            elif done and kind == "redo":
                self._note(REDO_NOTE.format(paths=_paths(done)))
            elif done:
                request = " ".join(turn.message.content.split())
                request = request[:120] + ("…" if len(request) > 120 else "")
                self._note(UNDO_NOTE.format(request=request, paths=_paths(done)))
            result["applied"] = restored or (kind == "rewind" and conversation)
            return result

    def _note(self, text: str) -> None:
        self.session.append(Message(role="user", content=text), note=True)

    def _no_checkpoints(self) -> str | None:
        cp = self.checkpoints
        if cp is None:
            return 'file checkpoints are off ("checkpoints": false in config.json)'
        if cp.disabled:
            return f"file checkpoints are off for this workspace: {cp.disabled}"
        return None

    def _files_sync(
        self, kind: str, turn: Turn | None, entry: dict | None, *, apply: bool,
        expect: list[dict] | None,
    ) -> dict[str, Any]:
        """Plan (and with ``apply``, carry out) a restore, all under the workspace's
        lock, so no turn in this workspace runs tools between the plan and the files
        being put back. Runs in a worker thread."""
        cp = self.checkpoints
        assert cp is not None
        try:
            with cp.locked():
                if apply:
                    busy = self.runtime.running_in(self.workspace, exclude=self.id)
                    if busy:
                        raise RewindError(f"session {busy} is running a turn in this "
                                          "workspace; wait for it to finish")
                now = cp.snapshot(self.id, "pre-restore")
                if now is None:
                    raise RewindError(f"could not snapshot the workspace: {cp.problem()}")
                plan = self._choose(kind, turn, entry, now)
                if plan["target"] is None:
                    return plan
                changes, warnings = cp.plan(plan["target"], plan["paths"], now)
                plan["warnings"] += warnings
                plan["changes"], plan["now"] = changes, now
                known = plan.pop("known")
                if changes and known:
                    edited = cp.changed(known, now)
                    plan["drift"] = sorted(c.path for c in changes if c.path in edited)
                if apply and expect is not None and [c.__dict__ for c in changes] != expect:
                    raise RewindError("the files changed since the preview; look at the "
                                      "changes again before putting them back")
                if not apply:
                    return plan
                if not changes:
                    if kind == "undo":  # its files are back already: mark it undone, so
                        plan.update(post=now, applied=True)  # the next undo goes further
                    return plan
                failed = cp.apply(plan["target"], changes)
                plan["failed"] = failed
                plan["failed_paths"] = {f.split(": ", 1)[0] for f in failed}
                plan["post"] = cp.snapshot(self.id, "post-restore")
                plan["applied"] = True
                return plan
        except CheckpointError as exc:
            raise RewindError(str(exc)) from exc

    def _choose(self, kind: str, turn: Turn | None, entry: dict | None,
                now: str) -> dict[str, Any]:
        """The target snapshot, the paths to put back and the turns undone."""
        plan: dict[str, Any] = {"target": None, "paths": set(), "turns": [], "warnings": [],
                                "changes": [], "drift": [], "failed": [],
                                "failed_paths": set(), "known": None, "applied": False}
        if kind == "redo":
            assert entry is not None
            plan.update(target=entry["pre"], paths=set(entry["paths"]), known=entry.get("post"))
            return plan
        cp = self.checkpoints
        assert cp is not None
        commits = turn_commits(self.session.checkpoints)
        branch = self.session.turns()
        cache: dict[str, set[str]] = {}

        def own(k: int) -> set[str] | None:
            """The paths turn ``branch[k]`` changed (None: it has no checkpoint)."""
            t = branch[k]
            before = commits.get(t.id, {}).get("before")
            if before is None:
                return None
            if t.id not in cache:
                # An interrupted turn has no "after": the next turn's start, or now.
                after = commits[t.id].get("after") or next(
                    (commits[u.id]["before"] for u in branch[k + 1:]
                     if "before" in commits.get(u.id, {})), now)
                cache[t.id] = cp.changed(before, after)
            return cache[t.id]

        if kind == "undo":
            undone = {t for r in active_restores(self.session.checkpoints)
                      for t in r.get("turns", [])}
            start = None
            for k in range(len(branch) - 1, -1, -1):
                if branch[k].id in undone:
                    continue
                paths = own(k)
                if paths is None:
                    # Before checkpoints were on, or its snapshot was skipped (stopped
                    # early, git failed): an older turn may still be undoable.
                    continue
                if paths:  # a turn that changed no files has nothing to undo
                    start = k
                    break
            if start is None:
                raise RewindError("nothing to undo: no earlier turn changed files")
            turn = branch[start]
            plan["turn"] = turn
        assert turn is not None
        start = next(k for k, t in enumerate(branch) if t.id == turn.id)
        target = commits.get(turn.id, {}).get("before")
        if target is None:
            plan["warnings"].append("that turn has no file checkpoint, so its files can't be "
                                    "put back (it ran before checkpoints were on)")
            return plan
        for k in range(start, len(branch)):
            paths = own(k)
            if paths is None:
                plan["warnings"].append("a later turn has no checkpoint; its changes stay: "
                                        f"{branch[k].message.content[:60]!r}")
                continue
            plan["paths"] |= paths
            shared = next((e.get("shared") for e in self.session.checkpoints
                           if e.get("turn") == branch[k].id and e.get("shared")), None)
            if shared:
                plan["warnings"].append(
                    f"session {shared} was also working in this folder during "
                    f"{branch[k].message.content[:40]!r}; its changes there are included")
        plan.update(target=target, turns=[t.id for t in branch[start:]], known=self._last_known())
        return plan

    def _last_known(self) -> str | None:
        """The newest snapshot of the files as ToolLoom left them: the end of a turn or
        of a restore."""
        for e in reversed(self.session.checkpoints):
            if e.get("type") == "checkpoint" and e.get("phase") == "after":
                return e["commit"]
            if e.get("type") == "restore" and e.get("post"):
                return e["post"]
        return None

    def _record_restore(self, plan: dict[str, Any], *, redo: str | None) -> None:
        """Record a restore. Its turns count as undone only if no path failed: a partly
        failed undo leaves them as they were, so the next undo retries the rest (the
        paths it did put back are recorded, for redo)."""
        entry: dict[str, Any] = {
            "type": "restore", "id": uuid.uuid4().hex[:12], "target": plan["target"],
            "pre": plan["now"], "post": plan.get("post"),
            "paths": [c.path for c in plan["changes"] if c.path not in plan["failed_paths"]],
            "turns": plan["turns"] if not redo and not plan["failed"] else [],
        }
        if plan["failed"]:
            entry["failed"] = plan["failed"]
        if redo:
            entry["redo"] = redo
        self.session.add_checkpoint(entry)

    @asynccontextmanager
    async def _claimed(self, *, files: bool):
        """Hold the session's lock, like a turn, after catching up with the file.
        Refuse while a turn runs here or in another process."""
        if self.running:
            raise RewindError("a turn is running; stop it first")
        lock = self.runtime.store.claim(self.id)
        if lock is None:
            raise SessionBusy(self.id)
        try:
            self.runtime.store.repair(self.session)
            yield
        finally:
            lock.release()

    def info(self) -> dict[str, Any]:
        return {
            **self.session.meta,
            "model": self.agent.model,
            "backend": self.runtime.gateway.backend(self.agent.model),  # who serves it
            "effort": self.agent.effort,  # what the user chose
            **self.effort_info(),
            "running": self.running or self.external,
            "external": self.external,
            "servers": self.hub.summary(),
            "skills": [
                {"name": s.name, "description": s.description, "path": str(s.path)}
                for s in self.skills()
            ],
            "toolbox": [{"name": n, "doc": d, "path": str(p)} for n, d, p in self.toolbox()],
            "compacted": self.session.compaction is not None,
            "checkpoints": {"on": self._no_checkpoints() is None,
                            "reason": self._no_checkpoints()},
        }

    async def close(self) -> None:
        task = self.task
        if task and not task.done() and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self.hub.close()
        await self.kernel.close()


class Runtime:
    def __init__(
        self,
        config: Config,
        *,
        gateway: Gateway | None = None,
        extra_servers: list[ServerSpec] | None = None,
    ) -> None:
        self.config = config
        self.gateway = gateway or build_gateway(config)
        self.store = SessionStore(config.sessions_dir)
        self.extra_servers = list(extra_servers or [])
        self.live: dict[str, AgentSession] = {}
        self._session_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._pool: dict[str, Connection] = {}
        self._starting: dict[str, asyncio.Future] = {}  # pool keys of servers starting
        self._checkpoints: dict[Path, Checkpoints] = {}  # one store per workspace

    def checkpoints_for(self, workspace: Path) -> Checkpoints | None:
        """The workspace's checkpoint store (shared by its sessions), or None when
        checkpoints are turned off."""
        if not self.config.checkpoints:
            return None
        ws = Path(workspace).resolve()
        if ws not in self._checkpoints:
            self._checkpoints[ws] = Checkpoints(ws, self.config.home / "checkpoints")
        return self._checkpoints[ws]

    def running_in(self, workspace: Path, *, exclude: str | None = None) -> str | None:
        """A session (other than ``exclude``) running a turn in ``workspace``, in this
        process or another one."""
        ws = Path(workspace).resolve()
        for sid, live in list(self.live.items()):  # also called from worker threads
            if sid != exclude and live.running and live.workspace.resolve() == ws:
                return sid
        for meta in self.store.list():
            sid = meta.get("id")
            if sid in (exclude, None) or sid in self.live:
                continue
            try:
                same = Path(meta.get("workspace", "")).resolve() == ws
            except (OSError, TypeError):
                continue
            if same and self.store.busy(sid):
                return sid
        return None

    def _project_servers(self, workspace: Path) -> dict[str, Any]:
        """The project's own MCP servers. A broken project config (a cloned repo's) is
        reported and ignored: it must not stop the session, or end a web server."""
        path = workspace / ".toolloom" / "config.json"
        try:
            local = _read_json(path)
        except SystemExit as exc:  # _read_json's message for the CLI
            log.warning("ignoring project MCP servers: %s", exc)
            return {}
        servers = local.get("mcpServers", local.get("mcp_servers", {}))
        if not isinstance(servers, dict):
            log.warning("ignoring mcpServers in %s: expected an object {...}", path)
            return {}
        return servers

    def _server_specs(self, workspace: Path) -> list[ServerSpec]:
        raw = {**self.config.mcp_servers, **self._project_servers(workspace)}
        if "workspace" in raw:
            log.warning("ignoring MCP config for reserved built-in server 'workspace'")
            del raw["workspace"]
        specs = []
        for name, value in raw.items():
            if not isinstance(value, dict):
                log.warning("ignoring MCP server %r: its config must be an object {...}", name)
                continue
            if value.get("disabled"):
                continue
            try:
                specs.append(ServerSpec.from_config(name, value))
            except (TypeError, ValueError) as exc:
                log.warning("ignoring MCP server %r: %s", name, exc)
        return specs + self.extra_servers

    @staticmethod
    def _pool_key(spec: ServerSpec) -> str:
        settings = {f.name: getattr(spec, f.name) for f in fields(spec) if f.name != "instance"}
        settings["instance"] = id(spec.instance) if spec.instance is not None else None
        return json.dumps(settings, sort_keys=True)

    async def _shared(self, spec: ServerSpec) -> Connection:
        """External servers are shared when their full connection settings match. A
        server that is slow to start delays only the callers that need it: nothing is
        locked while it starts, and callers wanting the same one wait for one start."""
        key = self._pool_key(spec)
        conn = self._pool.get(key)
        if conn is None:
            conn = self._pool[key] = Connection(spec)
            self._starting[key] = asyncio.ensure_future(self._start(key, conn))
        task = self._starting.get(key)
        if task is not None:
            await asyncio.shield(task)  # a caller giving up doesn't stop it for the others
        return conn

    async def _start(self, key: str, conn: Connection) -> None:
        try:
            await conn.start()
        except Exception as exc:  # noqa: BLE001 - a broken server is reported, never fatal
            log.warning("%s", exc)
            conn.error = conn.error or f"{type(exc).__name__}: {exc}"
        finally:
            if self._starting.get(key) is asyncio.current_task():  # not a newer start's
                del self._starting[key]

    async def _connect(self, hub: ToolHub, specs: list[ServerSpec]) -> None:
        """Attach the external servers, started side by side: opening a session waits
        for the slowest one, not for all of them in turn."""
        for conn in await asyncio.gather(*(self._shared(spec) for spec in specs)):
            hub.attach(conn)

    async def open(
        self,
        session_id: str | None = None,
        *,
        workspace: Path | str | None = None,
        model: str | None = None,
        approve: Approver | None = None,
        effort: str | None = None,
    ) -> AgentSession:
        """Open a session. `effort` sets the reasoning effort (for a new session, the
        config's default applies when it's None)."""
        override_effort = effort is not None
        effort = check_effort(effort)
        session = None
        created = session_id is None
        if session_id is None:
            session = self.store.create(
                Path(workspace or Path.cwd()), model or self.gateway.default_model
            )
            session.update_meta(effort=effort if override_effort else self.config.effort)
            session_id = session.id
        # Several web requests can resume a cold session at once. Its kernel and
        # in-memory transcript must have a single owner.
        async with self._session_locks.setdefault(session_id, asyncio.Lock()):
            live = self.live.get(session_id)
            if live is None:
                if session is None:
                    # Only read it: it may be running in another process, in the
                    # middle of a tool call. A turn repairs it under the session lock.
                    busy = self.store.busy(session_id)
                    session = self.store.load(session_id, repair=False)
                    if override_effort and not busy:
                        session.update_meta(effort=effort)
                try:
                    live = await self._open_session(session, model, approve)
                except BaseException:
                    if created:  # a workspace that isn't a folder, a kernel that won't start
                        with suppress(OSError, SessionBusy):
                            self.store.delete(session_id)
                    raise
                self.live[session_id] = live
            else:
                live.refresh()
                if override_effort:
                    live.set_effort(effort)
            return live

    async def _open_session(
        self, session: Session, model: str | None, approve: Approver | None
    ) -> AgentSession:
        ws = session.workspace
        ws.mkdir(parents=True, exist_ok=True)
        specs = self._server_specs(ws)

        hub = ToolHub(ws)
        kernel = Kernel(
            ws,
            python=self.config.python,
            call_tool=hub.call_code,
            tool_index=hub.code_index,
            extra_paths=toolbox_dirs(ws, self.config.home),
            env={
                "TOOLLOOM_HOME": str(self.config.home),
                "TOOLLOOM_SKILL_DIRS": json.dumps(
                    [str(d) for d in skill_dirs(ws, self.config.home)]
                ),
            },
        )
        await hub.add(
            ServerSpec(
                name="workspace",
                mode="direct",
                prefix=False,
                timeout=0,
                instance=create_server(ws, kernel),
            )
        )
        await self._connect(hub, specs)

        live = AgentSession(self, session, hub, kernel, model or session.meta.get("model"))
        live.agent.approve = approve
        return live

    # -- system prompt override (~/.toolloom/system_prompt.md) ----------------------------

    @property
    def prompt_file(self) -> Path:
        return self.config.home / "system_prompt.md"

    def base_prompt(self) -> str | None:
        try:
            text = self.prompt_file.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return text or None

    def set_base_prompt(self, text: str | None) -> None:
        if text and text.strip():
            self.prompt_file.parent.mkdir(parents=True, exist_ok=True)
            self.prompt_file.write_text(text.strip() + "\n", encoding="utf-8")
        else:
            self.prompt_file.unlink(missing_ok=True)

    # -- MCP server management (persisted to ~/.toolloom/config.json) -------------------

    def _config_file(self) -> Path:
        return self.config.home / "config.json"

    def _save_servers(self) -> None:
        path = self._config_file()
        data = _read_json(path)
        data["mcpServers"] = self.config.mcp_servers
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def servers(self) -> list[dict[str, Any]]:
        out = []
        for name, raw in self.config.mcp_servers.items():
            conn = self._pool.get(self._pool_key(ServerSpec.from_config(name, raw)))
            out.append({
                "name": name,
                "config": raw,
                "mode": raw.get("mode", "code"),
                "disabled": bool(raw.get("disabled")),
                "connected": bool(conn and conn.session is not None),
                "error": conn.error if conn else None,
                "tools": [
                    {"name": t.name, "description": (t.description or "").strip()}
                    for t in (conn.tools if conn else [])
                ],
            })
        return out

    async def _drop(self, name: str) -> None:
        raw = self.config.mcp_servers.get(name)
        if raw is None:
            return
        key = self._pool_key(ServerSpec.from_config(name, raw))
        conn = self._pool.get(key)
        keep = False
        for live in self.live.values():
            if name in self._project_servers(live.workspace):
                keep |= live.hub.connections.get(name) is conn
            else:
                live.hub.detach(name)
        if conn is not None and not keep:
            self._pool.pop(key, None)
            await conn.close()

    async def set_server(self, name: str, raw: dict[str, Any]) -> dict[str, Any]:
        """Add or replace an MCP server, persist it, and hot-attach it to live sessions."""
        if name == "workspace":
            raise ValueError("'workspace' is the built-in server")
        # Validated before it's saved: a bad value must not persist into config.json.
        ServerSpec.from_config(name, raw).check()
        await self._drop(name)
        self.config.mcp_servers[name] = raw
        self._save_servers()
        if not raw.get("disabled"):
            conn = await self._shared(ServerSpec.from_config(name, raw))
            for live in self.live.values():
                if name not in self._project_servers(live.workspace):
                    live.hub.attach(conn)
        return next(s for s in self.servers() if s["name"] == name)

    async def remove_server(self, name: str) -> None:
        await self._drop(name)
        self.config.mcp_servers.pop(name, None)
        self._save_servers()

    async def reconnect_server(self, name: str) -> dict[str, Any]:
        if name not in self.config.mcp_servers:
            raise KeyError(name)
        return await self.set_server(name, self.config.mcp_servers[name])

    async def close_session(self, session_id: str) -> None:
        async with self._session_locks.setdefault(session_id, asyncio.Lock()):
            live = self.live.pop(session_id, None)
            if live:
                await live.close()
                if not live.session.messages:  # don't keep sessions nobody used
                    try:
                        self.store.delete(session_id)
                    except SessionBusy:  # another process has just started using it
                        pass

    async def delete_session(self, session_id: str) -> None:
        """Close and delete a session; a turn running in this process is stopped.
        Raises SessionBusy, and changes nothing, while another process runs it."""
        live = self.live.get(session_id)
        if not (live and live.running) and self.store.busy(session_id):
            raise SessionBusy(session_id)
        workspace = live.workspace if live else next(
            (m.get("workspace") for m in self.store.list() if m.get("id") == session_id), None)
        await self.close_session(session_id)
        self.store.delete(session_id)
        cp = self.checkpoints_for(Path(workspace)) if workspace else None
        if cp is not None:  # its snapshots can go too
            await asyncio.to_thread(cp.drop, session_id)

    async def aclose(self) -> None:
        for sid in list(self.live):
            await self.close_session(sid)
        for conn in self._pool.values():
            await conn.close()
        self._pool.clear()
        await self.gateway.aclose()
