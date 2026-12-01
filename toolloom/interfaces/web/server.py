"""Web interface: a thin REST + SSE layer over the Runtime, plus a static UI.

Runs execute in background tasks; the UI subscribes to ``/stream`` and can
reconnect at any time (events are replayed from ``?after=<seq>``). Sending a
message while a run is active steers it instead of starting a second one (or, if
the run is already ending, starts the next one once it has finished).
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import socket
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ...config import Config
from ...core import skills as skill_store
from ...core.prompt import BASE as DEFAULT_PROMPT
from ...core.runtime import AgentSession, Runtime
from ...core.session import SessionBusy
from ...llm.types import EFFORTS, Image
from . import files

STATIC = Path(__file__).with_name("static")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
WILDCARD = ("0.0.0.0", "::", "")
# The UI is all same-origin: no remote images (a prompt-injected reply could otherwise
# leak data in an image URL), scripts, frames or connections.
INDEX_CSP = (
    "default-src 'self'; img-src 'self' data: blob:; connect-src 'self'; "
    "style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'; form-action 'none'"
)


def _hostname(host_header: str) -> str:
    """The host part of a Host header: "localhost:8000" -> "localhost", "[::1]:80" -> "[::1]"."""
    host_header = host_header.strip().lower()
    if host_header.startswith("["):
        return host_header.split("]", 1)[0] + "]"
    return host_header.rsplit(":", 1)[0]


def _as_host(addr: str) -> str:
    """An address as it appears in a Host header (IPv6 in brackets)."""
    addr = addr.strip().lower()
    return f"[{addr}]" if ":" in addr and not addr.startswith("[") else addr


def allowed_hosts(config: Config) -> set[str]:
    """Host header values this server answers to; any other may be DNS rebinding.

    Loopback names always; the bound address; for a wildcard bind (0.0.0.0, ::) this
    machine's name and addresses; plus `allowed_hosts` from the config (e.g. a name
    a reverse proxy or the LAN's DNS uses)."""
    hosts = {"127.0.0.1", "localhost", "[::1]"}
    bind = (config.host or "").strip()
    if bind in WILDCARD:
        try:
            name = socket.gethostname()
            hosts.add(name.lower())
            hosts.update(_as_host(str(info[4][0]).split("%", 1)[0])
                         for info in socket.getaddrinfo(name, None))
        except OSError:
            pass
    else:
        hosts.add(_as_host(bind))
    hosts.update(_as_host(str(h)) for h in getattr(config, "allowed_hosts", None) or [])
    return hosts


class RunState:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []
        self.changed = asyncio.Condition()
        self.finished = False
        self.subscribers = 0  # open /stream responses

    async def push(self, event: dict[str, Any]) -> None:
        event = {**event, "seq": len(self.events)}
        self.events.append(event)
        async with self.changed:
            self.changed.notify_all()


class WebApp:
    def __init__(self, runtime: Runtime) -> None:
        self.runtime = runtime
        self.runs: dict[str, RunState] = {}
        # A finished run's events stay this long after its last viewer left, for a
        # client that reconnects (or attaches just after a quick run ended).
        self.keep_finished = 60.0

    def release(self, sid: str, state: RunState) -> None:
        """Drop a finished run's event buffer once nobody has read it for a while."""
        if not (state.finished and state.subscribers == 0):
            return

        def drop() -> None:
            if self.runs.get(sid) is state and state.subscribers == 0:
                del self.runs[sid]

        asyncio.get_running_loop().call_later(self.keep_finished, drop)

    async def live(self, sid: str) -> AgentSession:
        try:
            return await self.runtime.open(sid)
        except KeyError as exc:
            raise HTTPException(404, f"no session {sid}") from exc

    def running(self, sid: str) -> bool:
        """Running here, or in another process (a subagent server started by Codex)."""
        live = self.runtime.live.get(sid)
        return bool(live and live.running) or self.runtime.store.busy(sid)

    async def writable(self, sid: str) -> AgentSession:
        live = await self.live(sid)
        if live.external:
            raise HTTPException(
                409, "this session is running in another ToolLoom process (e.g. a subagent "
                "server); wait for it to finish")
        return live

    async def start(self, live: AgentSession, text: str, images=None) -> None:
        state = RunState()
        self.runs[live.id] = state

        async def worker() -> None:
            try:
                async with aclosing(live.run(text, images)) as events:
                    async for event in events:
                        await state.push(event)
            except asyncio.CancelledError:
                await state.push({"type": "done", "stop_reason": "interrupted"})
            except Exception as exc:  # noqa: BLE001
                await state.push({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                await state.push({"type": "done", "stop_reason": "error"})
            finally:
                state.finished = True
                async with state.changed:
                    state.changed.notify_all()
                self.release(live.id, state)

        live.task = asyncio.create_task(worker())


def create_app(
    config: Config | None = None, runtime: Runtime | None = None, *, workspace: Path | None = None
) -> FastAPI:
    default_workspace = (workspace or Path.cwd()).resolve()
    if runtime is None:
        from ...config import load_config

        runtime = Runtime(config or load_config(default_workspace))
    web = WebApp(runtime)
    cfg = runtime.config

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await runtime.aclose()

    app = FastAPI(title="ToolLoom", lifespan=lifespan)
    app.state.web = web

    app.state.allowed_hosts = allowed_hosts(cfg)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # Blocks DNS-rebinding and cross-site requests from web pages you visit:
        # this server can run code, so only this origin may drive it.
        host = _hostname(request.headers.get("host") or "")
        if host not in request.app.state.allowed_hosts:
            return JSONResponse({"detail": "forbidden host"}, 403)
        origin = request.headers.get("origin")
        if origin and origin.split("://", 1)[-1] != request.headers.get("host"):
            return JSONResponse({"detail": "cross-origin request refused"}, 403)
        if request.method in ("POST", "PUT", "PATCH"):
            if "application/json" not in (request.headers.get("content-type") or ""):
                return JSONResponse({"detail": "send application/json"}, 415)
        return await call_next(request)

    async def body(request: Request) -> dict[str, Any]:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            data = {}
        return data if isinstance(data, dict) else {}

    @app.get("/api/config")
    async def get_config():
        return {
            "model": runtime.gateway.default_model,
            "backends": runtime.gateway.backends(),  # [{name, type, default}]
            "effort": cfg.effort,
            "efforts": list(EFFORTS),
            "workspace": str(default_workspace),
            "home": str(cfg.home),
        }

    @app.get("/api/models")
    async def models(refresh: bool = False):
        items = await runtime.gateway.list_models(refresh=refresh)
        return [
            {
                # qualified, so a stored id keeps its meaning if the default backend changes
                "id": runtime.gateway.qualify(m.id),
                "provider": m.provider,
                "context_window": m.context_window,
                "label": m.label,
                "efforts": list(m.efforts) if m.efforts is not None else None,
            }
            for m in items
        ]

    @app.get("/api/sessions")
    async def sessions():
        return [{**m, "running": web.running(m["id"])} for m in runtime.store.list()]

    @app.post("/api/sessions")
    async def create(request: Request):
        data = await body(request)
        workspace = Path(data.get("workspace") or default_workspace).expanduser()
        if not workspace.is_absolute():
            raise HTTPException(422, "workspace must be an absolute path")
        live = await runtime.open(workspace=workspace, model=data.get("model") or None)
        if "effort" in data:  # explicit, so null/"default" means the provider's default
            try:
                live.set_effort(data["effort"])
            except ValueError as exc:
                await runtime.close_session(live.id)
                raise HTTPException(422, str(exc)) from exc
        return live.info()

    @app.get("/api/sessions/{sid}")
    async def get_session(sid: str):
        live = await web.live(sid)
        # Load the model list first: it decides the model's effort levels in info().
        window = await runtime.gateway.context_window(live.agent.model)
        info = live.info()
        info["messages"] = [m.to_dict() for m in live.session.messages]
        info["summary"] = live.session.compaction.summary if live.session.compaction else None
        info["running"] = web.running(sid)
        info["external"] = live.external  # read-only here; the UI polls for progress
        info["context_window"] = window
        state = web.runs.get(sid)
        info["last_seq"] = len(state.events) if state else 0
        info["git_branch"] = files.git_branch(live.workspace)
        totals = {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}
        for m in live.session.messages:
            if m.usage:
                totals["input_tokens"] += m.usage.input_tokens + m.usage.cache_write_tokens
                totals["output_tokens"] += m.usage.output_tokens
                totals["cache_read_tokens"] += m.usage.cache_read_tokens
        info["usage"] = totals
        return info

    @app.post("/api/sessions/{sid}/title")
    async def set_title(sid: str, request: Request):
        title = str((await body(request)).get("title") or "").strip()[:200]
        if not title:
            raise HTTPException(422, "title is required")
        live = await web.writable(sid)
        live.session.update_meta(title=title, title_source="user")
        return {"title": title}

    def fs_errors(fn):
        try:
            return fn()
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise HTTPException(404, f"not found: {exc}") from exc

    @app.get("/api/fs/dirs")
    async def fs_dirs(path: str | None = None):
        return files.list_dirs(path)

    @app.get("/api/sessions/{sid}/files")
    async def list_files(sid: str, path: str = ""):
        live = await web.live(sid)
        return fs_errors(lambda: files.list_files(live.workspace, path))

    @app.get("/api/sessions/{sid}/file")
    async def read_file(sid: str, path: str):
        live = await web.live(sid)
        return fs_errors(lambda: files.read_file(live.workspace, path))

    @app.get("/api/sessions/{sid}/raw")
    async def raw_file(sid: str, path: str):
        live = await web.live(sid)
        target = fs_errors(lambda: files.inside(live.workspace, path))
        if not target.is_file():
            raise HTTPException(404, "not found")
        # Workspace files can come from anywhere (a cloned repo). Opened directly, an
        # .svg or .html would otherwise run script on this origin and drive the API.
        return FileResponse(target, headers={
            "Content-Security-Policy": "sandbox; default-src 'none'; img-src 'self' data:; "
                                       "style-src 'unsafe-inline'",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/sessions/{sid}/search")
    async def search(sid: str, q: str = ""):
        live = await web.live(sid)
        return await asyncio.to_thread(files.search_files, live.workspace, q)

    @app.get("/api/sessions/{sid}/changes")
    async def changes(sid: str):
        live = await web.live(sid)
        return await asyncio.to_thread(files.git_changes, live.workspace)

    @app.post("/api/sessions/{sid}/upload")
    async def upload(sid: str, request: Request):
        data = await body(request)
        name = Path(str(data.get("name") or "file")).name
        try:
            content = base64.b64decode(str(data.get("data") or ""), validate=True)
        except ValueError as exc:
            raise HTTPException(422, "data must be base64") from exc
        if len(content) > 50_000_000:
            raise HTTPException(413, "file too large (50 MB max)")
        live = await web.live(sid)
        folder = live.workspace / ".toolloom" / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        stem, suffix, n = target.stem, target.suffix, 1
        while target.exists():
            target = folder / f"{stem}-{n}{suffix}"
            n += 1
        target.write_bytes(content)
        return {"path": target.relative_to(live.workspace).as_posix(), "size": len(content)}

    # -- built-in tools (as reported by the workspace MCP server itself) ----------------

    builtin_cache: dict[str, Any] = {}

    @app.get("/api/tools")
    async def tools():
        if "tools" not in builtin_cache:
            from ...tools.builtin import INSTRUCTIONS, create_server
            from ...tools.kernel import Kernel

            kernel = Kernel(Path.cwd())  # never started; only the tool schemas are needed
            listed = await create_server(Path.cwd(), kernel).list_tools()
            await kernel.close()
            builtin_cache["tools"] = [
                {"name": t.name, "description": inspect.cleandoc(t.description or ""),
                 "schema": t.inputSchema} for t in listed
            ]
            builtin_cache["instructions"] = INSTRUCTIONS
        return {
            "builtin": {"server": "workspace", "transport": "MCP (in-memory)",
                        "tools": builtin_cache["tools"],
                        "instructions": builtin_cache["instructions"]},
            "servers": runtime.servers(),
        }

    # -- skills ---------------------------------------------------------------------------

    async def ws_for(sid: str | None) -> Path:
        if sid:
            return (await web.live(sid)).workspace
        return default_workspace

    def skill_errors(fn):
        try:
            return fn()
        except (ValueError, FileExistsError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/skills")
    async def list_skills(session: str | None = None):
        ws = await ws_for(session)
        return {"skills": skill_store.list_skills(ws, cfg.home), "workspace": str(ws),
                "global_dir": str(cfg.home / "skills"),
                "project_dir": str(ws / ".toolloom" / "skills")}

    @app.post("/api/skills")
    async def create_skill(request: Request):
        d = await body(request)
        ws = await ws_for(d.get("session"))
        root = skill_store.target_dir(d.get("scope", "global"), ws, cfg.home)
        folder = skill_errors(lambda: skill_store.create_skill(
            root, str(d.get("name") or "").strip(), str(d.get("description") or ""),
            str(d.get("instructions") or ""), overwrite=bool(d.get("overwrite"))))
        return {"installed": [folder.name], "dir": str(folder)}

    @app.post("/api/skills/install")
    async def install_skill(request: Request):
        d = await body(request)
        ws = await ws_for(d.get("session"))
        root = skill_store.target_dir(d.get("scope", "global"), ws, cfg.home)
        overwrite = bool(d.get("overwrite"))
        if d.get("url"):
            url = str(d["url"]).strip()
            try:
                names = await asyncio.to_thread(skill_store.install_url, root, url, overwrite)
            except (ValueError, FileExistsError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - network errors etc.
                raise HTTPException(422, f"install failed: {exc}") from exc
        else:
            try:
                data = base64.b64decode(str(d.get("data") or ""), validate=True)
            except ValueError as exc:
                raise HTTPException(422, "data must be base64") from exc
            names = skill_errors(lambda: skill_store.install_archive(
                root, str(d.get("filename") or "skill.zip"), data, overwrite))
        return {"installed": names, "dir": str(root)}

    @app.get("/api/skills/file")
    async def read_skill(path: str, session: str | None = None):
        ws = await ws_for(session)
        target = skill_errors(lambda: skill_store.check_skill_file(Path(path), ws, cfg.home))
        return {"path": str(target), "content": target.read_text(encoding="utf-8")}

    @app.post("/api/skills/file")
    async def save_skill(request: Request):
        d = await body(request)
        ws = await ws_for(d.get("session"))
        target = skill_errors(lambda: skill_store.check_skill_file(Path(str(d.get("path"))),
                                                                   ws, cfg.home))
        target.write_text(str(d.get("content") or ""), encoding="utf-8")
        return {"ok": True}

    @app.delete("/api/skills")
    async def delete_skill(path: str, session: str | None = None):
        ws = await ws_for(session)
        skill_errors(lambda: skill_store.delete_skill(Path(path), ws, cfg.home))
        return {"ok": True}

    # -- system prompt ----------------------------------------------------------------------

    @app.get("/api/prompt")
    async def get_prompt(session: str | None = None):
        out: dict[str, Any] = {
            "default": DEFAULT_PROMPT, "base": runtime.base_prompt() or DEFAULT_PROMPT,
            "custom": runtime.base_prompt() is not None, "file": str(runtime.prompt_file),
            "global_file": str(cfg.home / "AGENTS.md"),
        }
        gfile = cfg.home / "AGENTS.md"
        out["global_instructions"] = gfile.read_text(encoding="utf-8") if gfile.is_file() else ""
        if session:
            live = await web.live(session)
            pfile = live.workspace / "AGENTS.md"
            out["project_file"] = str(pfile)
            out["project_instructions"] = (pfile.read_text(encoding="utf-8")
                                           if pfile.is_file() else "")
            out["preview"] = live.system_prompt()
        return out

    @app.post("/api/prompt")
    async def set_prompt(request: Request):
        d = await body(request)
        text = d.get("base")
        runtime.set_base_prompt(None if not text or text.strip() == DEFAULT_PROMPT.strip()
                                else str(text))
        return {"custom": runtime.base_prompt() is not None}

    @app.post("/api/prompt/instructions")
    async def set_instructions(request: Request):
        d = await body(request)
        content = str(d.get("content") or "")
        if d.get("scope") == "project":
            target = (await web.live(str(d.get("session")))).workspace / "AGENTS.md"
        else:
            target = cfg.home / "AGENTS.md"
        if content.strip():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        else:
            target.unlink(missing_ok=True)
        return {"ok": True, "file": str(target)}

    @app.get("/api/mcp")
    async def mcp_servers():
        return runtime.servers()

    @app.post("/api/mcp")
    async def mcp_set(request: Request):
        data = await body(request)
        name = str(data.get("name") or "").strip()
        config = data.get("config")
        if not name or not name.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(422, "name must be letters, digits, - or _")
        if name == "workspace":
            raise HTTPException(422, "'workspace' is the built-in server")
        if not isinstance(config, dict) or not (config.get("command") or config.get("url")):
            raise HTTPException(422, "config needs a command or a url")
        try:
            return await runtime.set_server(name, config)
        except TypeError as exc:
            raise HTTPException(422, f"invalid server config: {exc}") from exc

    @app.delete("/api/mcp/{name}")
    async def mcp_delete(name: str):
        await runtime.remove_server(name)
        return {"ok": True}

    @app.post("/api/mcp/{name}/reconnect")
    async def mcp_reconnect(name: str):
        try:
            return await runtime.reconnect_server(name)
        except KeyError as exc:
            raise HTTPException(404, f"no server {name}") from exc

    @app.delete("/api/sessions/{sid}")
    async def delete(sid: str):
        try:
            await runtime.delete_session(sid)
        except SessionBusy as exc:  # running in another process
            raise HTTPException(409, str(exc)) from exc
        web.runs.pop(sid, None)
        return {"ok": True}

    @app.post("/api/sessions/{sid}/messages")
    async def send(sid: str, request: Request):
        data = await body(request)
        text = str(data.get("text") or "").strip()
        if not text:
            raise HTTPException(422, "text is required")
        live = await web.writable(sid)
        images = []
        for rel in data.get("images") or []:  # attached images, relative to the workspace
            try:
                images.append(Image.from_file(files.inside(live.workspace, str(rel))))
            except (OSError, PermissionError, ValueError) as exc:
                raise HTTPException(422, f"cannot attach {rel}: {exc}") from exc
        while live.running:
            if live.agent.steer(text, images) is not False:  # None: an older core
                return {"steered": True}
            # The run is ending and won't read it: send it as the next turn instead,
            # once this one has finished (then check again: another send may have won).
            task = live.task
            if task is not None and not task.done():
                await asyncio.wait({task})
        if live.external:  # another process claimed it meanwhile
            raise HTTPException(409, "this session is running in another ToolLoom process")
        await web.start(live, text, images)
        return {"started": True}

    @app.get("/api/sessions/{sid}/stream")
    async def stream(sid: str, after: int = 0):
        state = web.runs.get(sid)
        if state is None:
            raise HTTPException(404, "no run for this session")

        async def gen():
            index = max(after, 0)
            state.subscribers += 1
            try:
                while True:
                    while index < len(state.events):
                        yield f"data: {json.dumps(state.events[index], default=str)}\n\n"
                        index += 1
                    if state.finished:
                        return
                    async with state.changed:
                        try:
                            await asyncio.wait_for(state.changed.wait(), 15)
                        except TimeoutError:
                            yield ": keep-alive\n\n"
            finally:
                state.subscribers -= 1
                web.release(sid, state)

        return StreamingResponse(
            gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/api/sessions/{sid}/stop")
    async def stop(sid: str):
        live = runtime.live.get(sid)
        if live and live.task and not live.task.done():
            live.task.cancel()
        return {"ok": True}

    @app.post("/api/sessions/{sid}/model")
    async def set_model(sid: str, request: Request):
        model = str((await body(request)).get("model") or "").strip()
        if not model:
            raise HTTPException(422, "model is required")
        live = await web.writable(sid)
        live.set_model(model)
        await runtime.gateway.context_window(model)  # loads the model list for effort_info
        return {"model": model, "backend": runtime.gateway.backend(model), **live.effort_info()}

    @app.post("/api/sessions/{sid}/effort")
    async def set_effort(sid: str, request: Request):
        effort = (await body(request)).get("effort")  # null or "default" for the provider's
        live = await web.writable(sid)
        try:
            return {"effort": live.set_effort(effort), **live.effort_info()}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/sessions/{sid}/compact")
    async def compact(sid: str, request: Request):
        if web.running(sid):
            raise HTTPException(409, "session is running")
        live = await web.writable(sid)
        try:
            event = await live.compact((await body(request)).get("focus"))
        except SessionBusy as exc:  # another process claimed it since the check above
            raise HTTPException(409, str(exc)) from exc
        return {"compacted": event is not None, "summary": event and event["summary"]}

    @app.post("/api/sessions/{sid}/kernel/restart")
    async def restart_kernel(sid: str):
        live = await web.live(sid)
        await live.kernel.kill()
        return {"ok": True}

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={
            "Content-Security-Policy": INDEX_CSP, "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
        })

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def run_web(
    config: Config, host: str | None = None, port: int | None = None,
    *, workspace: Path | None = None,
) -> None:
    import uvicorn

    host = config.host = host or config.host  # the Host check follows the real address
    port = config.port = port or config.port
    if host not in LOOPBACK:
        print(f"WARNING: binding to {host}. Anyone who can reach it can run code as you.",
              flush=True)
    print(f"ToolLoom web UI → http://{host}:{port}", flush=True)
    uvicorn.run(create_app(config, workspace=workspace), host=host, port=port, log_level="warning")
