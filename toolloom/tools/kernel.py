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
MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # one protocol line (a Code Mode call, a cell's images)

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
        self._pending_call: Any = None  # id of the Code Mode call the cell is waiting on
        # images the last cell passed to show(), as {"media_type", "data"} dicts
        self.images: list[dict[str, str]] = []
        # absolute paths cells changed from Python (not subprocesses), collected until a
        # caller takes them with take_touched()
        self.touched: set[str] = set()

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
        self._tmp.mkdir(parents=True, exist_ok=True)  # close() removed it; cells write here
        try:
            self._proc = await asyncio.create_subprocess_exec(
                self.python,
                "-u",
                str(CHILD),
                cwd=str(self.cwd),
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
                limit=MAX_MESSAGE_BYTES,
                **kwargs,
            )
        except OSError as exc:
            raise RuntimeError(f"cannot start the Python kernel ({self.python}): {exc}") from exc
        try:
            ready = await asyncio.wait_for(self._read(), 30)
            if ready.get("op") != "ready":
                raise RuntimeError(f"kernel failed to start: {ready}")
        except BaseException:
            await self.kill()  # don't keep a half-started kernel as if it were alive
            raise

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
            self._pending_call = None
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
                # Interrupt first, like a user's stop: the kernel keeps its state and
                # bg() jobs (say, a dev server) keep running. Only a cell that ignores
                # the interrupt gets the kernel killed (with everything it started).
                await self._interrupt()
                if self._proc is not None:
                    note = (
                        f"timed out after {timeout:g}s — the cell was interrupted; kernel "
                        "state and background jobs were kept"
                    )
                else:
                    note = (
                        f"timed out after {timeout:g}s — the cell ignored the interrupt, so "
                        "the kernel was restarted: its state was lost and its background "
                        "jobs were stopped"
                    )
                return (
                    _read_capture(out_path)
                    + f"\n[{note}. Use a longer timeout, or run long jobs in the background.]",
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
                code_ = await self._exit_code()
                await self.kill()
                return (
                    _read_capture(out_path)
                    + f"\n[kernel process died (exit code {code_}) — restarted, state lost]",
                    True,
                )
            except ValueError as exc:  # an over-long or garbled protocol line
                # The pipe is out of step now: only a fresh kernel can be trusted.
                await self.kill()
                return (
                    _read_capture(out_path)
                    + f"\n[kernel protocol error ({exc}) — the kernel was restarted, state lost]",
                    True,
                )
            finally:
                try:
                    out_path.unlink(missing_ok=True)
                except OSError:  # Windows: a killed kernel may not have let go of it yet
                    pass
            return output, failed

    async def _exit_code(self) -> int | None:
        """The dead kernel's exit code: EOF on its stdout can come just before the exit."""
        proc = self._proc
        if proc is None:
            return None
        try:
            return await asyncio.wait_for(proc.wait(), 2)
        except TimeoutError:
            return None

    def take_touched(self) -> set[str]:
        """The files cells changed from Python since the last call (then forgets them)."""
        touched, self.touched = self.touched, set()
        return touched

    async def _serve_until_done(self) -> dict[str, Any]:
        while True:
            msg = await self._read()
            op = msg.get("op")
            if op == "done":
                # also when an interrupted cell ends: its files still count
                self.touched.update(msg.get("touched") or ())
                return msg
            if op == "call":
                if self.call_tool is None:
                    reply = {"ok": False, "error": "no MCP tools are available in this kernel"}
                else:
                    # Remembered while it runs: an interrupt must answer it, or the
                    # kernel would never see the interrupt (see _interrupt).
                    self._pending_call = msg.get("id")
                    try:
                        ok, value = await self.call_tool(msg["server"], msg["tool"], msg["args"])
                    except Exception as exc:  # noqa: BLE001
                        ok, value = False, f"{type(exc).__name__}: {exc}"
                    reply = {"ok": True, "value": value} if ok else {"ok": False, "error": value}
                self._pending_call = None
                await self._write({"op": "result", "id": msg.get("id"), **reply})

    async def _interrupt(self) -> None:
        """Stop the running cell but keep kernel state when possible (KeyboardInterrupt)."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return
        try:
            # Only the kernel process: a running sh() child is killed by sh() when
            # KeyboardInterrupt unwinds it, while bg() jobs keep running. On Windows
            # the kernel leads its own process group (sh() and bg() commands have
            # theirs), and its console handler turns Ctrl-Break into SIGINT. With no
            # console to share (a windowless host) this fails, and the kernel is killed.
            if os.name == "posix":
                os.kill(proc.pid, signal.SIGINT)
            else:
                os.kill(proc.pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
            if self._pending_call is not None:
                # The cell waits for this result in a blocking read, where Windows
                # can't deliver the interrupt: answer it so the cell can stop.
                pending, self._pending_call = self._pending_call, None
                await self._write(
                    {"op": "result", "id": pending, "ok": False, "error": "interrupted"}
                )
            saved, self.call_tool = self.call_tool, None
            try:
                done = await asyncio.wait_for(self._serve_until_done(), 3)
                # what the cell showed before it stopped still reaches the model
                self.images = list(done.get("images") or [])
                return
            finally:
                self.call_tool = saved
        except (TimeoutError, EOFError, ProcessLookupError, OSError, ValueError):
            pass
        await self.kill()

    async def kill(self) -> None:
        proc, self._proc = self._proc, None
        self._pending_call = None
        if proc is not None:
            # In its own task: if this kill is cancelled midway, the next kill() or
            # close() still finishes it instead of leaking the process.
            self._reaping = asyncio.ensure_future(self._end(proc, self._reaping))
        if self._reaping is not None:
            await asyncio.shield(self._reaping)
            self._reaping = None

    async def _end(self, proc: asyncio.subprocess.Process,
                   previous: asyncio.Future | None) -> None:
        if previous is not None:  # an earlier kernel whose kill was cancelled
            await asyncio.gather(previous, return_exceptions=True)
        if proc.returncode is None:
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGKILL)
                else:  # /T: the whole tree, including sh() and bg() commands
                    await asyncio.to_thread(_taskkill, proc.pid)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            if os.name == "posix":
                self._kill_sh_groups()
        await proc.wait()

    def _kill_sh_groups(self) -> None:
        """POSIX: sh() and bg() run each command in its own process group, outside
        the kernel's, and leave a marker here while the group exists; kill those groups
        along with the kernel. (Windows has no groups that outlive their tree:
        taskkill /T on the kernel ends every command it started.)"""
        for marker in self._tmp.glob("*.pgid"):
            try:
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


def _taskkill(pid: int) -> None:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True,
                   check=False)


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
