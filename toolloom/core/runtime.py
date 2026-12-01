"""Runtime: wires config → gateway, MCP servers, kernel, sessions → agents.

Interfaces (CLI, web, anything else) only talk to this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import aclosing
from dataclasses import fields
from pathlib import Path
from typing import Any
from weakref import WeakValueDictionary

from ..config import Config, _read_json
from ..llm.gateway import Gateway, build_provider
from ..llm.types import check_effort
from ..tools.builtin import create_server
from ..tools.hub import Connection, ServerSpec, ToolHub
from ..tools.kernel import Kernel
from .agent import Agent, Approver
from .prompt import (
    build_system_prompt,
    discover_skills,
    discover_toolbox,
    skill_dirs,
    toolbox_dirs,
)
from .session import Session, SessionBusy, SessionStore

log = logging.getLogger("toolloom")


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
        )
        self.task: asyncio.Task | None = None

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
        self._pool_lock = asyncio.Lock()

    def _project_servers(self, workspace: Path) -> dict[str, Any]:
        local = _read_json(workspace / ".toolloom" / "config.json")
        return local.get("mcpServers", local.get("mcp_servers", {}))

    def _server_specs(self, workspace: Path) -> list[ServerSpec]:
        raw = {**self.config.mcp_servers, **self._project_servers(workspace)}
        if "workspace" in raw:
            log.warning("ignoring MCP config for reserved built-in server 'workspace'")
            del raw["workspace"]
        specs = [ServerSpec.from_config(n, v) for n, v in raw.items() if not v.get("disabled")]
        return specs + self.extra_servers

    @staticmethod
    def _pool_key(spec: ServerSpec) -> str:
        settings = {f.name: getattr(spec, f.name) for f in fields(spec) if f.name != "instance"}
        settings["instance"] = id(spec.instance) if spec.instance is not None else None
        return json.dumps(settings, sort_keys=True)

    async def _shared(self, spec: ServerSpec) -> Connection:
        """External servers are shared when their full connection settings match."""
        key = self._pool_key(spec)
        async with self._pool_lock:
            conn = self._pool.get(key)
            if conn is None:
                conn = Connection(spec)
                try:
                    await conn.start()
                except ConnectionError as exc:
                    log.warning("%s", exc)
                self._pool[key] = conn
            return conn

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
                live = await self._open_session(session, model, approve)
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
        for spec in specs:
            hub.attach(await self._shared(spec))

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
        ServerSpec.from_config(name, raw)  # validate field names early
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
        await self.close_session(session_id)
        self.store.delete(session_id)

    async def aclose(self) -> None:
        for sid in list(self.live):
            await self.close_session(sid)
        for conn in self._pool.values():
            await conn.close()
        self._pool.clear()
        await self.gateway.aclose()
