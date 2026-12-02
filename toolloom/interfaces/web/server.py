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
import re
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
from ...core.runtime import AgentSession, RewindError, Runtime
from ...core.session import SessionBusy, SessionGone
from ...llm.types import EFFORTS, Image, ProviderError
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
# Session ids are made by SessionStore.create ("20261202-070219-6b6278"); anything else
# (say "..\\..\\x") must never reach a path join.
SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
MAX_UPLOAD = 50_000_000
# A request body: an upload's base64 plus room for the rest of the JSON.
MAX_BODY = MAX_UPLOAD * 4 // 3 + 1_000_000


def check_sid(sid: str) -> str:
    if not SESSION_ID.fullmatch(sid):
        raise HTTPException(404, f"no session {sid}")
    return sid


def field(data: dict[str, Any], key: str, kind: type = str) -> Any:
    """`data[key]` when it is missing, null or a `kind`; a 422 naming the key otherwise
    (so `{"model": 5}` is an error, not a model named "5")."""
    value = data.get(key)
    if value is not None and not isinstance(value, kind):
        what = {str: "a string", list: "a list", dict: "an object",
                bool: "true or false"}.get(kind, kind.__name__)
        raise HTTPException(422, f"{key} must be {what}")
    return value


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
            return await self.runtime.open(check_sid(sid))
        except KeyError as exc:
            raise HTTPException(404, f"no session {sid}") from exc
        except (ValueError, OSError) as exc:  # damaged metadata, workspace now a file...
            raise HTTPException(
                422, f"cannot open session {sid}: {type(exc).__name__}: {exc}") from exc

    def running(self, sid: str) -> bool:
        """Running here, or in another process (a subagent server started by Codex)."""
        live = self.runtime.live.get(check_sid(sid))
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
            except SessionGone as exc:
                await state.push({"type": "error", "message": str(exc)})
                await state.push({"type": "done", "stop_reason": "error"})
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
            # The media type itself: "text/plain; x=application/json" is a "simple"
            # content type a cross-site form may send without a CORS preflight.
            ctype = (request.headers.get("content-type") or "").split(";", 1)[0]
            if ctype.strip().lower() != "application/json":
                return JSONResponse({"detail": "send application/json"}, 415)
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unexpected(_request: Request, exc: Exception):
        # Still logged with its traceback; the UI gets a message it can show.
        return JSONResponse({"detail": f"internal error: {type(exc).__name__}: {exc}"}, 500)

    async def body(request: Request) -> dict[str, Any]:
        # Bounded before it is read: refused by its Content-Length, or (without one)
        # once the streamed bytes pass the limit.
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                too_big = int(declared) > MAX_BODY
            except ValueError as exc:
                raise HTTPException(400, "invalid Content-Length") from exc
            if too_big:
                raise HTTPException(413, f"request body too large ({MAX_BODY} bytes max)")
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BODY:
                raise HTTPException(413, f"request body too large ({MAX_BODY} bytes max)")
            chunks.append(chunk)
        raw = b"".join(chunks)
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw)
        except ValueError as exc:  # also bytes that aren't UTF-8
            raise HTTPException(400, f"invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise HTTPException(422, "the body must be a JSON object")
        return data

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
        raw = field(data, "workspace") or str(default_workspace)
        model = field(data, "model") or None
        if "\0" in raw:
            raise HTTPException(422, "workspace must not contain a NUL character")
        workspace = Path(raw).expanduser()
        if not workspace.is_absolute():
            raise HTTPException(422, "workspace must be an absolute path")
        # In a thread: a path on an unreachable share can block for many seconds.
        if not await asyncio.to_thread(lambda: not workspace.exists() or workspace.is_dir()):
            raise HTTPException(422, f"workspace is not a folder: {workspace}")
        try:
            live = await runtime.open(workspace=workspace, model=model)
        except (OSError, ValueError) as exc:  # e.g. a folder it may not create
            raise HTTPException(422, f"cannot open workspace {workspace}: {exc}") from exc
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
        # id, turn (a rewind can go to just before it) and note (written by ToolLoom)
        info["messages"] = [
            {**m.to_dict(), **live.session.describe(i)}
            for i, m in enumerate(live.session.messages)
        ]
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
        title = (field(await body(request), "title") or "").strip()[:200]
        if not title:
            raise HTTPException(422, "title is required")
        live = await web.writable(sid)
        live.session.update_meta(title=title, title_source="user")
        return {"title": title}

    async def fs_errors(fn):
        # In a thread: a path on a slow or unreachable share (\\host\share) can block
        # for many seconds, and must not freeze every other request meanwhile.
        try:
            return await asyncio.to_thread(fn)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise HTTPException(404, f"not found: {exc}") from exc
        except (OSError, ValueError) as exc:  # NUL bytes, invalid names, too long, ...
            raise HTTPException(422, f"invalid path: {exc}") from exc

    @app.get("/api/fs/dirs")
    async def fs_dirs(path: str | None = None):
        return await fs_errors(lambda: files.list_dirs(path))

    @app.get("/api/sessions/{sid}/files")
    async def list_files(sid: str, path: str = ""):
        live = await web.live(sid)
        return await fs_errors(lambda: files.list_files(live.workspace, path))

    @app.get("/api/sessions/{sid}/file")
    async def read_file(sid: str, path: str):
        live = await web.live(sid)
        return await fs_errors(lambda: files.read_file(live.workspace, path))

    @app.get("/api/sessions/{sid}/raw")
    async def raw_file(sid: str, path: str):
        live = await web.live(sid)
        target = await fs_errors(lambda: files.inside(live.workspace, path))
        # is_file() raises (ENAMETOOLONG, a bad name) where a 404 is the right answer
        if not await fs_errors(lambda: target.is_file()):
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
        name = files.safe_name(field(data, "name") or "file")
        encoded = field(data, "data") or ""
        if len(encoded) > MAX_UPLOAD * 4 // 3 + 4:  # don't decode what is too big anyway
            raise HTTPException(413, "file too large (50 MB max)")
        try:
            content = base64.b64decode(encoded, validate=True)
        except ValueError as exc:
            raise HTTPException(422, "data must be base64") from exc
        if len(content) > MAX_UPLOAD:
            raise HTTPException(413, "file too large (50 MB max)")
        live = await web.live(sid)

        def save() -> Path:
            folder = live.workspace / ".toolloom" / "uploads"
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / name
            stem, suffix, n = target.stem, target.suffix, 1
            while target.exists():
                target = folder / f"{stem}-{n}{suffix}"
                n += 1
            target.write_bytes(content)
            return target

        target = await fs_errors(save)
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

    async def skill_errors(fn):
        try:
            return await asyncio.to_thread(fn)  # an archive can take a while to unpack
        except (ValueError, FileExistsError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(422, f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/skills")
    async def list_skills(session: str | None = None):
        ws = await ws_for(session)
        return {"skills": skill_store.list_skills(ws, cfg.home), "workspace": str(ws),
                "global_dir": str(cfg.home / "skills"),
                "project_dir": str(ws / ".toolloom" / "skills")}

    async def skill_root(d: dict[str, Any]) -> Path:
        ws = await ws_for(field(d, "session"))
        scope = d.get("scope", "global")
        return await skill_errors(lambda: skill_store.target_dir(scope, ws, cfg.home))

    @app.post("/api/skills")
    async def create_skill(request: Request):
        d = await body(request)
        root = await skill_root(d)
        name, description = field(d, "name") or "", field(d, "description") or ""
        instructions = field(d, "instructions") or ""
        folder = await skill_errors(lambda: skill_store.create_skill(
            root, name.strip(), description, instructions, overwrite=bool(d.get("overwrite"))))
        return {"installed": [folder.name], "dir": str(folder)}

    @app.post("/api/skills/install")
    async def install_skill(request: Request):
        d = await body(request)
        root = await skill_root(d)
        overwrite = bool(d.get("overwrite"))
        if field(d, "url"):
            url = d["url"].strip()
            try:
                names = await asyncio.to_thread(skill_store.install_url, root, url, overwrite)
            except (ValueError, FileExistsError, OSError) as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 - network errors etc.
                raise HTTPException(422, f"install failed: {exc}") from exc
        else:
            try:
                data = base64.b64decode(field(d, "data") or "", validate=True)
            except ValueError as exc:
                raise HTTPException(422, "data must be base64") from exc
            filename = field(d, "filename") or "skill.zip"
            names = await skill_errors(lambda: skill_store.install_archive(
                root, filename, data, overwrite))
        return {"installed": names, "dir": str(root)}

    @app.get("/api/skills/file")
    async def read_skill(path: str, session: str | None = None):
        ws = await ws_for(session)
        target = await skill_errors(lambda: skill_store.check_skill_file(Path(path), ws,
                                                                         cfg.home))
        content = await skill_errors(lambda: target.read_text(encoding="utf-8",
                                                              errors="replace"))
        return {"path": str(target), "content": content}

    @app.post("/api/skills/file")
    async def save_skill(request: Request):
        d = await body(request)
        ws = await ws_for(field(d, "session"))
        path, content = Path(field(d, "path") or ""), field(d, "content") or ""
        target = await skill_errors(lambda: skill_store.check_skill_file(path, ws, cfg.home))
        await skill_errors(lambda: target.write_text(content, encoding="utf-8"))
        return {"ok": True}

    @app.delete("/api/skills")
    async def delete_skill(path: str, session: str | None = None):
        ws = await ws_for(session)
        await skill_errors(lambda: skill_store.delete_skill(Path(path), ws, cfg.home))
        return {"ok": True}

    # -- system prompt ----------------------------------------------------------------------

    @app.get("/api/prompt")
    async def get_prompt(session: str | None = None):
        out: dict[str, Any] = {
            "default": DEFAULT_PROMPT, "base": runtime.base_prompt() or DEFAULT_PROMPT,
            "custom": runtime.base_prompt() is not None, "file": str(runtime.prompt_file),
            "global_file": str(cfg.home / "AGENTS.md"),
        }
        def text_of(path: Path) -> str:  # hand-edited files may not be UTF-8
            return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""

        out["global_instructions"] = text_of(cfg.home / "AGENTS.md")
        if session:
            live = await web.live(session)
            pfile = live.workspace / "AGENTS.md"
            out["project_file"] = str(pfile)
            out["project_instructions"] = text_of(pfile)
            out["preview"] = live.system_prompt()
        return out

    @app.post("/api/prompt")
    async def set_prompt(request: Request):
        text = field(await body(request), "base")
        runtime.set_base_prompt(None if not text or text.strip() == DEFAULT_PROMPT.strip()
                                else text)
        return {"custom": runtime.base_prompt() is not None}

    @app.post("/api/prompt/instructions")
    async def set_instructions(request: Request):
        d = await body(request)
        content = field(d, "content") or ""
        if d.get("scope") == "project":
            if not field(d, "session"):
                raise HTTPException(422, "session is required for project instructions")
            target = (await web.live(d["session"])).workspace / "AGENTS.md"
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
        name = (field(data, "name") or "").strip()
        config = data.get("config")
        if not name or not name.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(422, "name must be letters, digits, - or _")
        if name == "workspace":
            raise HTTPException(422, "'workspace' is the built-in server")
        if not isinstance(config, dict) or not (config.get("command") or config.get("url")):
            raise HTTPException(422, "config needs a command or a url")
        for key, kind in (("command", str), ("url", str), ("args", list), ("env", dict),
                          ("headers", dict), ("cwd", str)):
            field(config, key, kind)
        if not all(isinstance(a, str) for a in config.get("args") or []):
            raise HTTPException(422, "args must be a list of strings")
        if not isinstance(config.get("timeout") or 0, (int, float)):
            raise HTTPException(422, "timeout must be a number of seconds")
        try:
            return await runtime.set_server(name, config)
        except (TypeError, ValueError) as exc:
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
            await runtime.delete_session(check_sid(sid))
        except SessionBusy as exc:  # running in another process
            raise HTTPException(409, str(exc)) from exc
        web.runs.pop(sid, None)
        return {"ok": True}

    @app.post("/api/sessions/{sid}/messages")
    async def send(sid: str, request: Request):
        data = await body(request)
        text = (field(data, "text") or "").strip()
        if not text:
            raise HTTPException(422, "text is required")
        # Attached images: workspace-relative paths, or {media_type, data} (base64) as a
        # rewind hands back the message it set aside.
        given = field(data, "images", list) or []
        if not all(isinstance(i, str) or (isinstance(i, dict) and isinstance(i.get("data"), str))
                   for i in given):
            raise HTTPException(
                422, "images must be a list of workspace-relative paths or "
                "{media_type, data} objects")
        live = await web.writable(sid)
        images = []
        for n, item in enumerate(given, 1):
            try:
                if isinstance(item, str):
                    images.append(await asyncio.to_thread(
                        Image.from_file, files.inside(live.workspace, item)))
                else:
                    if len(item["data"]) > MAX_UPLOAD * 4 // 3 + 4:
                        raise ValueError("image too large")
                    # The type is sniffed from the bytes, never taken from the client.
                    images.append(Image.from_bytes(base64.b64decode(item["data"], validate=True)))
            except (OSError, ValueError) as exc:
                what = item if isinstance(item, str) else f"image {n}"
                raise HTTPException(422, f"cannot attach {what}: {exc}") from exc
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
        live = runtime.live.get(check_sid(sid))
        if live and live.task and not live.task.done():
            live.task.cancel()
        return {"ok": True}

    @app.post("/api/sessions/{sid}/model")
    async def set_model(sid: str, request: Request):
        model = (field(await body(request), "model") or "").strip()
        if not model:
            raise HTTPException(422, "model is required")
        live = await web.writable(sid)
        live.set_model(model)
        warning = await runtime.gateway.unlisted(model)  # also loads the list for effort_info
        return {"model": model, "backend": runtime.gateway.backend(model),
                "warning": warning, **live.effort_info()}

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
            event = await live.compact(field(await body(request), "focus") or None)
        except SessionBusy as exc:  # another process claimed it since the check above
            raise HTTPException(409, str(exc)) from exc
        except (ProviderError, RuntimeError) as exc:  # the summary call failed or was empty
            raise HTTPException(502, f"compaction failed: {exc}") from exc
        return {"compacted": event is not None, "summary": event and event["summary"]}

    async def restoring(sid: str, action):
        """Undo, redo or rewind: refused (409) while a turn runs or the session or
        workspace is busy; 422 when there is nothing to do."""
        if web.running(sid):
            raise HTTPException(409, "session is running")
        live = await web.writable(sid)
        try:
            return await action(live)
        except SessionBusy as exc:
            raise HTTPException(409, str(exc)) from exc
        except RewindError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/sessions/{sid}/turns")
    async def turns(sid: str):
        return (await web.live(sid)).turns()

    @app.post("/api/sessions/{sid}/rewind")
    async def rewind(sid: str, request: Request):
        data = await body(request)
        turn, expect = field(data, "turn") or "", field(data, "expect", list)
        conversation, with_files = field(data, "conversation", bool), field(data, "files", bool)
        preview = bool(field(data, "preview", bool))
        return await restoring(sid, lambda live: live.rewind(
            turn, conversation=conversation is not False, files=with_files is not False,
            preview=preview, expect=expect))

    @app.post("/api/sessions/{sid}/undo")
    async def undo(sid: str, request: Request):
        data = await body(request)
        expect = field(data, "expect", list)
        return await restoring(sid, lambda live: live.undo(
            preview=bool(field(data, "preview", bool)), expect=expect))

    @app.post("/api/sessions/{sid}/redo")
    async def redo(sid: str, request: Request):
        data = await body(request)
        expect = field(data, "expect", list)
        return await restoring(sid, lambda live: live.redo(
            preview=bool(field(data, "preview", bool)), expect=expect))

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
