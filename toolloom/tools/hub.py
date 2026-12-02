"""ToolHub: every tool the agent can use comes through an MCP client session.

Each server is exposed in one of two modes:

* ``direct`` – its tools are sent to the model as function-calling tools
  (the built-in workspace server is direct, with unprefixed names).
* ``code``   – (default for external servers) its tools are NOT sent to the
  model; they become ``mcp.<server>.<tool>(...)`` functions inside the python
  kernel, documented in the system prompt. This is "Code Mode": the model
  chains many tool calls in one script and only the printed result enters the
  context window.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import keyword
import logging
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

from mcp import ClientSession, types

from ..llm.types import MAX_IMAGE_BYTES, Image, ToolSpec, sniff_image

log = logging.getLogger("toolloom.tools")

# `_meta` key on every tools/call: the calling session's workspace folder. Servers are
# shared by all sessions, so a server that works on files (e.g. `toolloom agent-server`)
# reads this to default to the caller's folder instead of the one it was started in.
WORKSPACE_META = "toolloom/workspace"


@dataclass
class ServerSpec:
    name: str
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] | None = None
    transport: str | None = None  # "http" (streamable) | "sse"; inferred from url
    mode: str = "code"  # "code" | "direct"
    prefix: bool = True  # direct tools are named server__tool
    timeout: float = 300.0
    # seconds to start and list tools: a server that never answers must not hang the session
    startup_timeout: float = 30.0
    instance: Any = None  # an in-process FastMCP / low-level Server

    @classmethod
    def from_config(cls, name: str, raw: dict[str, Any]) -> ServerSpec:
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        if "type" in raw and "transport" not in raw:
            known["transport"] = raw["type"]
        return cls(name=name, **known)

    def check(self) -> None:
        """Raise ValueError for a setting the server could not start with."""
        _check(self)


@dataclass
class ToolOutput:
    text: str
    is_error: bool = False
    structured: Any = None
    images: list[Image] = field(default_factory=list)


class Connection:
    """One live MCP client session, owned by a dedicated task (anyio scopes need that)."""

    def __init__(self, spec: ServerSpec) -> None:
        self.spec = spec
        self.session: ClientSession | None = None
        self.tools: list[types.Tool] = []
        self.instructions: str | None = None
        self.error: str | None = None
        self._ready = asyncio.Event()
        self._stop = asyncio.Event()
        self._task: asyncio.Task | None = None

    @property
    def name(self) -> str:
        return self.spec.name

    async def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name=f"mcp:{self.name}")
        await self._ready.wait()
        if self.error:
            raise ConnectionError(f"MCP server {self.name!r}: {self.error}")

    async def _open(self, stack: AsyncExitStack) -> ClientSession:
        spec = self.spec
        if spec.instance is not None:
            from mcp.shared.memory import create_connected_server_and_client_session

            server = getattr(spec.instance, "_mcp_server", spec.instance)
            return await stack.enter_async_context(
                create_connected_server_and_client_session(server)
            )
        if spec.command:
            import os

            from mcp.client.stdio import StdioServerParameters, stdio_client

            params = StdioServerParameters(
                command=spec.command,
                args=spec.args,
                env={**os.environ, **(spec.env or {})},
                cwd=spec.cwd,
            )
            read, write = await stack.enter_async_context(stdio_client(params))
        elif spec.url:
            if (spec.transport or "").lower() == "sse" or spec.url.rstrip("/").endswith("/sse"):
                from mcp.client.sse import sse_client

                read, write = await stack.enter_async_context(
                    sse_client(spec.url, headers=spec.headers)
                )
            else:
                from mcp.client.streamable_http import streamablehttp_client

                read, write, _ = await stack.enter_async_context(
                    streamablehttp_client(spec.url, headers=spec.headers)
                )
        else:
            raise ValueError("server needs `command`, `url` or an in-process instance")
        session = await stack.enter_async_context(ClientSession(read, write))
        init = await session.initialize()
        self.instructions = init.instructions
        return session

    async def _run(self) -> None:
        try:
            async with AsyncExitStack() as stack:
                _check(self.spec)  # before asyncio.timeout() reads startup_timeout
                limit = self.spec.startup_timeout or None
                deadline = asyncio.timeout(limit)
                try:
                    async with deadline:
                        self.session = await self._open(stack)
                        await self.refresh()
                except TimeoutError:
                    if not deadline.expired():  # a timeout of the server's own, say
                        raise
                    raise TimeoutError(f"no answer within {limit:g} s of starting") from None
                self._ready.set()
                await self._stop.wait()
        except Exception as exc:  # noqa: BLE001
            self.error = _describe(exc)
            if self.spec.command and self.error.endswith("Connection closed"):
                self.error += " (the server exited; run its command in a terminal to see why)"
            log.warning("MCP server %s failed: %s", self.name, self.error)
        finally:
            self.session = None
            self._ready.set()

    async def refresh(self) -> None:
        assert self.session is not None
        tools, cursor = [], None
        while True:
            page = (
                await self.session.list_tools(cursor=cursor)
                if cursor
                else (await self.session.list_tools())
            )
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor:
                break
        self.tools = tools
        if self.instructions is None and self.spec.instance is not None:
            self.instructions = getattr(self.spec.instance, "instructions", None)

    async def call(
        self, tool: str, args: dict[str, Any], meta: dict[str, Any] | None = None
    ) -> ToolOutput:
        if self.session is None:
            return ToolOutput(f"MCP server {self.name!r} is not connected ({self.error})", True)
        timeout = timedelta(seconds=self.spec.timeout) if self.spec.timeout else None
        session = self.session
        # The SDK assigns this id synchronously when call_tool starts, so reading it
        # here names exactly this request (it has no public accessor).
        request_id = getattr(session, "_request_id", None)
        try:
            result = await session.call_tool(
                tool, args, read_timeout_seconds=timeout, meta=meta
            )
        except asyncio.CancelledError:
            # The SDK doesn't tell the server when a caller gives up, so the handler
            # (e.g. a python cell) would keep running. Send notifications/cancelled.
            if request_id is not None:
                await asyncio.shield(_send_cancel(session, request_id))
            raise
        except Exception as exc:  # noqa: BLE001 - protocol errors become tool errors
            return ToolOutput(f"{type(exc).__name__}: {exc}", True)
        return _convert(result)

    async def close(self) -> None:
        self._stop.set()
        if self._task and not self._ready.is_set():  # still starting: nothing to wind down
            self.error = self.error or "closed while starting"
            self._task.cancel()
        if self._task:
            # wait(), not wait_for(): a task cancelled above must not raise here
            done, _ = await asyncio.wait({self._task}, timeout=10)
            if not done:
                self._task.cancel()


async def _send_cancel(session: ClientSession, request_id: int) -> None:
    note = types.CancelledNotification(
        params=types.CancelledNotificationParams(
            requestId=request_id, reason="interrupted by the user"
        )
    )
    try:
        await session.send_notification(types.ClientNotification(note))
    except Exception:  # noqa: BLE001 - the server may already be gone
        log.debug("could not send cancellation for request %s", request_id, exc_info=True)


def _describe(exc: BaseException) -> str:
    """`Type: message` of what went wrong; anyio's task groups wrap it in groups."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}".rstrip(": ")


def _check(spec: ServerSpec) -> None:
    """Reject config.json mistakes (wrong types) with a message naming the key."""
    expected: dict[str, tuple[type, ...]] = {
        "command": (str,), "url": (str,), "cwd": (str,), "transport": (str,),
        "args": (list,), "env": (dict,), "headers": (dict,),
        "timeout": (int, float), "startup_timeout": (int, float),
    }
    for key, types_ in expected.items():
        value = getattr(spec, key)
        if value is not None and (not isinstance(value, types_) or isinstance(value, bool)):
            kind = " or ".join(t.__name__ for t in types_)
            raise ValueError(f"{key!r} must be {kind}, not {type(value).__name__}")
    if spec.mode not in ("code", "direct"):
        raise ValueError(f"'mode' must be \"code\" or \"direct\", not {spec.mode!r}")


def _convert(result: types.CallToolResult) -> ToolOutput:
    parts, images = [], []
    for item in result.content:
        if isinstance(item, types.TextContent):
            parts.append(item.text)
        elif isinstance(item, types.ImageContent):
            # Typed by its bytes, not the server's mimeType: an image whose data doesn't
            # match its type is rejected by the provider on every later turn.
            try:
                raw = base64.b64decode(item.data, validate=True)
            except (binascii.Error, ValueError):
                raw = b""
            media_type = sniff_image(raw)
            if media_type is None:
                parts.append(f"[{item.mimeType} image omitted: not a PNG, JPEG, GIF or WebP]")
            elif len(raw) > MAX_IMAGE_BYTES:
                parts.append(f"[image omitted: {len(raw) / 1e6:.1f} MB is over the limit]")
            else:
                images.append(Image(media_type, item.data))
        elif isinstance(item, types.EmbeddedResource):
            res = item.resource
            parts.append(getattr(res, "text", None) or f"[resource {res.uri}]")
        elif isinstance(item, types.ResourceLink):
            parts.append(f"[resource link {item.uri}]")
    text = "\n".join(parts)
    structured = result.structuredContent
    if not text and structured is not None:
        text = json.dumps(structured, indent=2, default=str)
    return ToolOutput(
        text=text, is_error=bool(result.isError), structured=structured, images=images
    )


def py_name(name: str) -> str:
    ident = re.sub(r"\W", "_", name)
    if not ident or ident[0].isdigit() or keyword.iskeyword(ident):
        ident = f"_{ident}"
    return ident


class ToolHub:
    """The set of MCP servers one agent session can use."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.connections: dict[str, Connection] = {}
        self._owned: set[str] = set()
        self._meta = {WORKSPACE_META: str(workspace)} if workspace is not None else None

    async def add(self, spec: ServerSpec) -> Connection:
        conn = Connection(spec)
        await conn.start()
        self.connections[spec.name] = conn
        self._owned.add(spec.name)
        return conn

    def attach(self, conn: Connection) -> None:
        """Share a connection owned elsewhere (e.g. a runtime-wide server pool)."""
        self.connections[conn.name] = conn

    def detach(self, name: str) -> None:
        if name not in self._owned:
            self.connections.pop(name, None)

    # -- direct tools -------------------------------------------------------------------

    def _direct(self) -> dict[str, tuple[Connection, types.Tool]]:
        table = {}
        for conn in self.connections.values():
            if conn.spec.mode != "direct":
                continue
            for tool in conn.tools:
                name = f"{conn.name}__{tool.name}" if conn.spec.prefix else tool.name
                table[name] = (conn, tool)
        return table

    def tool_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                name=name,
                description=tool.description or "",
                input_schema=tool.inputSchema or {"type": "object", "properties": {}},
            )
            for name, (_, tool) in self._direct().items()
        ]

    async def call(self, name: str, args: dict[str, Any]) -> ToolOutput:
        entry = self._direct().get(name)
        if entry is None:
            known = ", ".join(sorted(self._direct()))
            return ToolOutput(f"Unknown tool {name!r}. Available tools: {known}", True)
        if "__invalid_json__" in args:
            return ToolOutput(
                f"Arguments were not valid JSON: {args['__invalid_json__'][:500]}", True
            )
        conn, tool = entry
        return await conn.call(tool.name, args, self._meta)

    # -- code mode ----------------------------------------------------------------------

    def _code(self) -> dict[str, Connection]:
        return {py_name(c.name): c for c in self.connections.values() if c.spec.mode == "code"}

    def code_index(self) -> dict[str, dict[str, list[Any]]]:
        """{py_server: {py_tool: [server, tool, {py_arg: arg}, [py_arg, ...]]}} for the kernel.

        The third item maps argument names that aren't Python identifiers (shown in the
        signature as py_name(arg)) back to the names the server expects; the fourth is
        the parameter order of the documented signature, for binding positional args.
        """
        return {
            server: {
                py_name(t.name): [
                    conn.name,
                    t.name,
                    _arg_renames(t.inputSchema),
                    [py_name(k) for k, _, _ in _ordered_props(t.inputSchema)],
                ]
                for t in conn.tools
            }
            for server, conn in self._code().items()
        }

    async def call_code(self, server: str, tool: str, args: dict[str, Any]) -> tuple[bool, Any]:
        conn = self.connections.get(server)
        if conn is None:
            return False, f"unknown MCP server {server!r}"
        out = await conn.call(tool, args, self._meta)
        if out.is_error:
            return False, out.text
        value = out.structured
        if isinstance(value, dict) and set(value) == {"result"}:
            value = value["result"]
        if value is None:
            try:
                value = json.loads(out.text)
            except (json.JSONDecodeError, TypeError):
                value = out.text
        if out.images:  # show(result) in the kernel passes these to the model
            images = [{"media_type": i.media_type, "data": i.data} for i in out.images]
            value = {"result": value, "images": images}
        return True, value

    def code_api_doc(self, max_desc: int = 400) -> str:
        """Python-style signatures for every Code Mode tool (goes in the system prompt)."""
        blocks = []
        for server, conn in sorted(self._code().items()):
            if conn.error:
                blocks.append(f"# mcp.{server}: unavailable ({conn.error})")
                continue
            lines = [
                f"# mcp.{server}"
                + (f" — {conn.instructions.strip()[:300]}" if conn.instructions else "")
            ]
            for tool in conn.tools:
                desc = " ".join((tool.description or "").split())
                if len(desc) > max_desc:
                    desc = desc[:max_desc] + "…"
                lines.append(f"mcp.{server}.{py_name(tool.name)}({_signature(tool.inputSchema)})")
                if desc:
                    lines.append(f"    {desc}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def instructions(self) -> list[tuple[str, str]]:
        return [
            (c.name, c.instructions)
            for c in self.connections.values()
            if c.spec.mode == "direct" and c.instructions
        ]

    def summary(self) -> list[dict[str, Any]]:
        return [
            {
                "name": c.name,
                "mode": c.spec.mode,
                "connected": c.session is not None,
                "error": c.error,
                "tools": [t.name for t in c.tools],
                "tool_details": [
                    {"name": t.name, "description": (t.description or "").strip()}
                    for t in c.tools
                ],
                "builtin": c.name in self._owned,
            }
            for c in self.connections.values()
        ]

    async def close(self) -> None:
        for name in list(self._owned):
            await self.connections[name].close()
        self.connections.clear()
        self._owned.clear()


_PY_TYPES = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
    "null": "None",
}


def _arg_renames(schema: dict[str, Any] | None) -> dict[str, str]:
    props = (schema or {}).get("properties") or {}
    return {py_name(k): k for k in props if py_name(k) != k}


def _ordered_props(schema: dict[str, Any] | None) -> list[tuple[str, dict[str, Any], bool]]:
    """(key, prop, required) in signature order: required first, then optional."""
    props = (schema or {}).get("properties") or {}
    required = set((schema or {}).get("required") or [])
    items = [(k, p if isinstance(p, dict) else {}, k in required) for k, p in props.items()]
    return sorted(items, key=lambda item: not item[2])


def _signature(schema: dict[str, Any] | None) -> str:
    params = []
    for key, prop, is_required in _ordered_props(schema):
        kind = prop.get("type")
        if isinstance(kind, list):
            hint = " | ".join(_PY_TYPES.get(k, k) for k in kind)
        elif "enum" in prop:
            hint = "Literal[" + ", ".join(repr(v) for v in prop["enum"][:8]) + "]"
        else:
            hint = _PY_TYPES.get(kind, "Any")
        param = f"{py_name(key)}: {hint}"
        if not is_required:
            param += f" = {prop.get('default')!r}"
        params.append(param)
    return ", ".join(params)
