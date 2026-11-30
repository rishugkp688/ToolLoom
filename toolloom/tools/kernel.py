"""Host side of the persistent Python kernel (one per session)."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio

CHILD = Path(__file__).with_name("_kernel_child.py")
MAX_CAPTURE_BYTES = 4_000_000

# (server, tool, args) -> (ok, value_or_error)
ToolCaller = Callable[[str, str, dict[str, Any]], Awaitable[tuple[bool, Any]]]
ToolIndex = Callable[[], dict[str, dict[str, list[Any]]]]


class Kernel:
    def __init__(
        self,
        cwd: Path,
        *,
        python: str | None = None,
        call_tool: ToolCaller | None = None,
        tool_index: ToolIndex | None = None,
        extra_paths: list[Path] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.cwd = Path(cwd)
        self.python = python or sys.executable
        self.call_tool = call_tool
        self.tool_index = tool_index or (lambda: {})
        self.extra_paths = [str(p) for p in extra_paths or []]
        self.env = env or {}
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._tmp = Path(tempfile.mkdtemp(prefix="toolloom-kernel-"))
        self._cells = 0
        self._reaping: asyncio.Future | None = None  # a killed kernel not yet waited for
        # images the last cell passed to show(), as {"media_type", "data"} dicts
        self.images: list[dict[str, str]] = []

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        if self.alive:
            return
        env = {
            **os.environ,
            **self.env,
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "TOOLLOOM_PYTHONPATH": json.dumps(self.extra_paths),
            "TOOLLOOM_KERNEL_TMP": str(self._tmp),  # sh() records its process groups here
        }
        kwargs: dict[str, Any] = {}
        if os.name == "posix":
            kwargs["start_new_session"] = True
        else:
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        self.cwd.mkdir(parents=True, exist_ok=True)
        self._proc = await asyncio.create_subprocess_exec(
            self.python,
            "-u",
            str(CHILD),
            cwd=str(self.cwd),
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=64 * 1024 * 1024,
            **kwargs,
        )
        ready = await asyncio.wait_for(self._read(), 30)
        if ready.get("op") != "ready":
            raise RuntimeError(f"kernel failed to start: {ready}")

    async def _read(self) -> dict[str, Any]:
        assert self._proc and self._proc.stdout
        line = await self._proc.stdout.readline()
        if not line:
            raise EOFError("kernel exited")
        return json.loads(line)

    async def _write(self, obj: dict[str, Any]) -> None:
        assert self._proc and self._proc.stdin
        self._proc.stdin.write((json.dumps(obj, default=str) + "\n").encode())
        await self._proc.stdin.drain()

    async def execute(self, code: str, timeout: float = 120.0) -> tuple[str, bool]:
        """Run ``code``; return (output, is_error). State persists between calls."""
        async with self._lock:
            self.images = []
            await self.start()
            self._cells += 1
            out_path = self._tmp / f"cell-{self._cells}.out"
            try:
                # Inside the try: a kernel that died since the last cell breaks the pipe.
                await self._write(
                    {"op": "exec", "code": code, "out": str(out_path), "tools": self.tool_index()}
                )
                done = await asyncio.wait_for(self._serve_until_done(), timeout)
                output, failed = _read_capture(out_path), bool(done.get("error"))
                self.images = list(done.get("images") or [])
            except TimeoutError:
                await self.kill()
                return (
                    _read_capture(out_path)
                    + f"\n[timed out after {timeout:g}s — the kernel was restarted and its state "
                    "was lost. Use a longer timeout, or run long jobs in the background.]",
                    True,
                )
            except asyncio.CancelledError:
                # Finish the interrupt before the lock is released, or the next cell
                # would read the kernel's pipe alongside it. A plain task.cancel()
                # arrives once (asyncio.shield covers it); an anyio cancel scope (an
                # MCP request cancelled by notifications/cancelled) re-cancels every
                # await, so it needs a shielded scope.
                interrupt = asyncio.ensure_future(self._interrupt())
                with anyio.CancelScope(shield=True):
                    while not interrupt.done():
                        try:
                            await asyncio.shield(interrupt)
                        except asyncio.CancelledError:
                            pass
                raise
            except (EOFError, ConnectionError, BrokenPipeError):
                code_ = self._proc.returncode if self._proc else None
                await self.kill()
                return (
                    _read_capture(out_path)
                    + f"\n[kernel process died (exit code {code_}) — restarted, state lost]",
                    True,
                )
            finally:
                out_path.unlink(missing_ok=True)
            return output, failed

    async def _serve_until_done(self) -> dict[str, Any]:
        while True:
            msg = await self._read()
            op = msg.get("op")
            if op == "done":
                return msg
            if op == "call":
                if self.call_tool is None:
                    reply = {"ok": False, "error": "no MCP tools are available in this kernel"}
                else:
                    try:
                        ok, value = await self.call_tool(msg["server"], msg["tool"], msg["args"])
                    except Exception as exc:  # noqa: BLE001
                        ok, value = False, f"{type(exc).__name__}: {exc}"
                    reply = {"ok": True, "value": value} if ok else {"ok": False, "error": value}
                await self._write({"op": "result", "id": msg.get("id"), **reply})

    async def _interrupt(self) -> None:
        """Stop the running cell but keep kernel state when possible (KeyboardInterrupt)."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return
        if os.name == "posix":
            try:
                # Only the kernel process: a running sh() child is killed by sh() when
                # KeyboardInterrupt unwinds it, while bg() jobs keep running.
                os.kill(proc.pid, signal.SIGINT)
                saved, self.call_tool = self.call_tool, None
                try:
                    await asyncio.wait_for(self._serve_until_done(), 3)
                    return
                finally:
                    self.call_tool = saved
            except (TimeoutError, EOFError, ProcessLookupError, OSError):
                pass
        await self.kill()

    async def kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        check=False,
                    )
            except (ProcessLookupError, PermissionError):
                proc.kill()
            self._kill_sh_groups()
            # Reaped in its own task: if this kill is cancelled mid-wait, the next
            # kill() or close() still finishes it instead of leaking the process.
            self._reaping = asyncio.ensure_future(proc.wait())
        if self._reaping is not None:
            await asyncio.shield(self._reaping)
            self._reaping = None

    def _kill_sh_groups(self) -> None:
        """sh() and bg() run each command in its own process group, outside the
        kernel's, and leave a marker here while it runs; kill those groups along with
        the kernel."""
        for marker in self._tmp.glob("*.pgid"):
            try:
                if os.name == "posix":
                    os.killpg(int(marker.read_text()), signal.SIGKILL)
            except (ValueError, OSError):
                pass
            marker.unlink(missing_ok=True)

    async def restart(self) -> None:
        await self.kill()
        await self.start()

    async def close(self) -> None:
        await self.kill()
        for f in self._tmp.glob("*"):
            f.unlink(missing_ok=True)
        try:
            self._tmp.rmdir()
        except OSError:
            pass


def _read_capture(path: Path) -> str:
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_CAPTURE_BYTES + 1)
    except FileNotFoundError:
        return ""
    text = data[:MAX_CAPTURE_BYTES].decode("utf-8", "replace")
    if len(data) > MAX_CAPTURE_BYTES:
        text += f"\n[output truncated at {MAX_CAPTURE_BYTES} bytes]"
    return text
