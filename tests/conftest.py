from __future__ import annotations

from pathlib import Path

import pytest
from mcp.server.fastmcp import FastMCP

from toolloom.config import Config
from toolloom.core.runtime import Runtime
from toolloom.llm.fake import FakeProvider
from toolloom.llm.gateway import Gateway
from toolloom.tools.hub import ServerSpec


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


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def make_runtime(tmp_path: Path):
    runtimes: list[Runtime] = []

    def factory(replies=None, *, window: int = 100_000, servers=None, config=None, titles=False):
        fake = FakeProvider(replies or [], context_window=window)
        gateway = Gateway({"fake": fake}, default_provider="fake", default_model="fake")
        cfg = config or Config(home=tmp_path / "home")
        cfg.agent.auto_title = titles
        rt = Runtime(cfg, gateway=gateway,
                     extra_servers=servers if servers is not None else
                     [ServerSpec(name="calc", instance=calc_server())])
        rt.fake = fake  # type: ignore[attr-defined]
        runtimes.append(rt)
        return rt

    yield factory


async def collect(agen):
    return [event async for event in agen]
