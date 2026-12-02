from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP

from toolloom.config import Config
from toolloom.core.runtime import Runtime
from toolloom.llm.fake import FakeProvider
from toolloom.llm.gateway import Gateway
from toolloom.tools.hub import ServerSpec

# --- portable shell commands (sh() runs /bin/sh on POSIX, cmd.exe on Windows) ---------

WINDOWS = sys.platform == "win32"
PY = subprocess.list2cmdline([sys.executable]) if WINDOWS else shlex.quote(sys.executable)


def sleep_cmd(seconds: float, pidfile: Path | None = None) -> str:
    """A shell command that sleeps, optionally writing its own pid to `pidfile` first
    (so a test can check that killing the shell also ended what it started)."""
    record = "open(sys.argv[1], 'w').write(str(os.getpid())); " if pidfile else ""
    cmd = f'{PY} -c "import os, sys, time; {record}time.sleep({seconds})"'
    if pidfile:
        cmd += " " + (subprocess.list2cmdline([str(pidfile)]) if WINDOWS
                      else shlex.quote(str(pidfile)))
    return cmd


def pid_alive(pid: int) -> bool:
    if not WINDOWS:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    import ctypes

    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    try:
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


async def read_pid(pidfile: Path, wait: float = 10.0) -> int:
    import asyncio

    for _ in range(int(wait / 0.05)):
        try:
            return int(pidfile.read_text())
        except (OSError, ValueError):
            await asyncio.sleep(0.05)
    raise AssertionError(f"{pidfile} was never written")


async def gone(pid: int, wait: float = 5.0) -> bool:
    import asyncio

    for _ in range(int(wait / 0.1)):
        if not pid_alive(pid):
            return True
        await asyncio.sleep(0.1)
    return False


def can_symlink(tmp_path: Path) -> bool:
    """Windows needs Developer Mode or admin rights to create symlinks."""
    try:
        (tmp_path / ".symlink-probe").symlink_to(tmp_path)
    except OSError:
        return False
    (tmp_path / ".symlink-probe").unlink()
    return True


def calc_server() -> FastMCP:
    server = FastMCP("calc", instructions="A tiny calculator.")

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    @server.tool()
    def fail(reason: str) -> str:
        """Always fails."""
        raise ValueError(reason)

    return server


_REAL_DOTENVS = {(Path(__file__).resolve().parents[1] / ".env").resolve()}
_ISOLATED = ("TOOLLOOM_", "COMMANDCODE_", "MODEL_CONTEXT_WINDOW", "AWS_PROFILE",
             "AWS_REGION", "AWS_DEFAULT_REGION")


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Tests must not see the developer's own settings: drop ToolLoom/provider env vars
    and never load the checkout's real .env (load_config reads it)."""
    from toolloom import config as config_module

    for key in list(os.environ):
        if key.startswith(_ISOLATED):
            monkeypatch.delenv(key, raising=False)
    real = config_module._load_dotenv
    monkeypatch.setattr(
        config_module, "_load_dotenv",
        lambda paths: real([p for p in paths if p.resolve() not in _REAL_DOTENVS]),
    )


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def make_runtime(tmp_path: Path):
    runtimes: list[Runtime] = []

    def factory(replies=None, *, window: int = 100_000, servers=None, config=None, titles=False,
                checkpoints=False):
        fake = FakeProvider(replies or [], context_window=window)
        gateway = Gateway({"fake": fake}, default_provider="fake", default_model="fake")
        cfg = config or Config(home=tmp_path / "home")
        cfg.agent.auto_title = titles
        cfg.checkpoints = checkpoints  # git snapshots are slow; tests that need them opt in
        rt = Runtime(cfg, gateway=gateway,
                     extra_servers=servers if servers is not None else
                     [ServerSpec(name="calc", instance=calc_server())])
        rt.fake = fake  # type: ignore[attr-defined]
        runtimes.append(rt)
        return rt

    yield factory


async def collect(agen):
    return [event async for event in agen]
