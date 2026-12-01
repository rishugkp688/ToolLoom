"""Regression tests for edge cases in the loop, tools, kernel and interfaces."""

from __future__ import annotations

import asyncio
import io
import json

import pytest
from mcp.server.fastmcp import FastMCP

from toolloom.core.skills import install_url
from toolloom.interfaces.cli import CLI
from toolloom.interfaces.web.server import _hostname
from toolloom.llm.anthropic import to_anthropic_messages
from toolloom.llm.types import Message, ToolCall
from toolloom.tools.builtin import create_server
from toolloom.tools.hub import ServerSpec
from toolloom.tools.kernel import Kernel

from .conftest import collect, gone, read_pid, sleep_cmd
from .test_tools import make_hub


async def test_closing_the_run_at_a_yield_still_records_every_tool_result(
    make_runtime, workspace
):
    two_calls = Message(
        role="assistant",
        tool_calls=[
            ToolCall("c1", "python", {"code": "1"}),
            ToolCall("c2", "python", {"code": "2"}),
        ],
    )
    rt = make_runtime([two_calls])
    live = await rt.open(workspace=workspace)
    events = live.run("go")
    async for ev in events:
        if ev["type"] == "tool_start":  # stop consuming before the first call runs
            break
    await events.aclose()
    results = [m for m in live.session.messages if m.role == "tool"]
    assert [m.tool_call_id for m in results] == ["c1", "c2"]
    assert all(m.is_error and "interrupted" in m.content for m in results)
    # the session stays usable: the next turn sends a valid transcript
    rt.fake.queue("ok")
    assert (await collect(live.run("again")))[-1]["stop_reason"] == "end_turn"
    await rt.aclose()


async def test_edit_rejects_empty_old_string_and_read_reports_offset_past_end(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        (workspace / "a.txt").write_text("one\ntwo\n")
        out = await hub.call(
            "edit", {"path": "a.txt", "old_string": "", "new_string": "x", "replace_all": True}
        )
        assert out.is_error and "empty" in out.text
        assert (workspace / "a.txt").read_text() == "one\ntwo\n"
        out = await hub.call("read", {"path": "a.txt", "offset": 10})
        assert not out.is_error and "only 2 lines" in out.text
    finally:
        await hub.close()
        await kernel.close()


def dashed_server() -> FastMCP:
    server = FastMCP("dashed")

    @server.tool()
    def echo(args: dict) -> dict:
        """Echo the arguments."""
        return args

    # A schema key that isn't a Python identifier, as many servers use.
    server._tool_manager._tools["echo"].parameters = {
        "type": "object",
        "properties": {"max-results": {"type": "integer"}},
    }
    return server


async def test_code_mode_maps_python_argument_names_back(workspace):
    hub, kernel = await make_hub(workspace)
    seen = {}

    async def spy(server, tool, args):
        seen.update(args)
        return True, None

    try:
        await hub.add(ServerSpec(name="dashed", instance=dashed_server()))
        assert "mcp.dashed.echo(max_results: int = None)" in hub.code_api_doc()
        kernel.call_tool = spy
        out, err = await kernel.execute("mcp.dashed.echo(max_results=3)")
        assert not err, out
        assert seen == {"max-results": 3}
    finally:
        await hub.close()
        await kernel.close()


async def test_interrupting_a_cell_keeps_background_jobs_running(workspace):
    k = Kernel(workspace)
    try:
        await k.execute(f"job = bg({sleep_cmd(30)!r}, name='server')")
        task = asyncio.create_task(k.execute(f"sh({sleep_cmd(30)!r})"))
        await asyncio.sleep(1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        out, _ = await k.execute("job.alive")
        assert out == "True\n"
        await k.execute("job.stop()")
    finally:
        await k.close()


async def test_cli_resume_unknown_id_keeps_the_current_session(make_runtime, workspace):
    rt = make_runtime()
    cli = CLI(rt, workspace=workspace, model=None, confirm=False)
    await cli.open()
    before = cli.live
    await cli.command("/resume no-such-session")
    assert cli.live is before and before.id in rt.live
    assert (await cli.turn("still works")) == "echo: still works"
    await rt.aclose()


async def test_cli_confirmation_requires_an_answer(make_runtime, workspace, monkeypatch):
    rt = make_runtime()
    cli = CLI(rt, workspace=workspace, model=None, confirm=True)
    try:
        call = ToolCall("c1", "write", {"path": "out.txt", "content": "hello"})
        monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
        assert await cli.approve(call)
        assert not await cli.approve(call)  # EOF is different from pressing Enter
    finally:
        await rt.aclose()


async def test_edit_preserves_unrelated_line_endings(make_runtime, workspace):
    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    path = workspace / "mixed.txt"
    path.write_bytes(b"first\r\nsecond\r\nthird\r\nlast\n")
    try:
        result = await live.hub.call("edit", {
            "path": "mixed.txt", "old_string": "second\nthird", "new_string": "two\nthree",
        })
        assert not result.is_error, result.text
        assert path.read_bytes() == b"first\r\ntwo\r\nthree\r\nlast\n"
    finally:
        await rt.aclose()


def test_standalone_server_uses_toolloom_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("TOOLLOOM_HOME", str(home))
    kernel = create_server(tmp_path).kernel
    assert str(home / "tools") in kernel.extra_paths
    assert str(home / "skills") in json.loads(kernel.env["TOOLLOOM_SKILL_DIRS"])
    assert kernel.env["TOOLLOOM_HOME"] == str(home)


def test_host_header_parsing():
    assert _hostname("localhost:8000") == "localhost"
    assert _hostname("127.0.0.1") == "127.0.0.1"
    assert _hostname("[::1]:8000") == "[::1]"
    assert _hostname("[::1]") == "[::1]"


def test_skill_urls_must_be_https(tmp_path):
    with pytest.raises(ValueError, match="https"):
        install_url(tmp_path, "http://example.com/skill.zip")


def test_anthropic_drops_whitespace_only_assistant_text():
    msgs = [
        Message(role="user", content="hi"),
        Message(role="assistant", content="\n\n", tool_calls=[ToolCall("t1", "read", {})]),
        Message(role="tool", tool_call_id="t1", content="ok"),
    ]
    blocks = to_anthropic_messages(msgs)[1]["content"]
    assert [b["type"] for b in blocks] == ["tool_use"]


async def test_closing_the_run_mid_reply_keeps_the_partial_text(make_runtime, workspace):
    rt = make_runtime(["a long reply"])
    live = await rt.open(workspace=workspace)
    events = live.run("go")
    async for ev in events:
        if ev["type"] == "text_delta":
            break
    await events.aclose()
    last = live.session.messages[-1]
    assert last.role == "assistant" and last.content == "a long reply"
    assert last.stop_reason == "interrupted"
    await rt.aclose()


async def test_bg_stop_ends_everything_the_command_started(workspace):
    k = Kernel(workspace)
    try:
        # A compound command keeps the shell as the parent of the sleeper; stopping
        # only the shell would leave it (a dev server, in real use) running.
        pidfile = workspace / "sleeper.pid"
        command = sleep_cmd(300, pidfile) + "&& echo never"
        out, err = await k.execute(f"j = bg({command!r}, name='srv')\nj.pid")
        assert not err, out
        sleeper = await read_pid(pidfile)
        await k.execute("j.stop()")
        assert await gone(sleeper)
    finally:
        await k.close()


async def test_killing_the_kernel_also_ends_bg_jobs(workspace):
    k = Kernel(workspace)
    pidfile = workspace / "sleeper.pid"
    command = sleep_cmd(300, pidfile) + "&& echo never"
    out, err = await k.execute(f"bg({command!r}, name='srv').pid")
    assert not err, out
    sleeper = await read_pid(pidfile)
    await k.close()
    assert await gone(sleeper)


async def test_a_kernel_that_died_between_cells_is_reported_and_restarted(workspace):
    k = Kernel(workspace)
    try:
        await k.execute("x = 1")
        real_write = k._write

        async def broken_pipe(_obj):
            k._write = real_write
            raise BrokenPipeError

        k._write = broken_pipe
        out, failed = await k.execute("x")
        assert failed and "kernel process died" in out
        assert await k.execute("1 + 1") == ("2\n", False)  # a fresh kernel
    finally:
        await k.close()


async def test_parallel_python_calls_keep_their_own_images(workspace):
    from mcp.shared.memory import create_connected_server_and_client_session

    png = (b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    (workspace / "a.png").write_bytes(png)
    server = create_server(workspace)
    try:
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            shows, plain = await asyncio.gather(
                client.call_tool("python", {"code": "import time; show('a.png'); time.sleep(0.3)"}),
                client.call_tool("python", {"code": "'no image here'"}),
            )
    finally:
        await server.kernel.close()  # the in-memory transport cancels the server's lifespan
    assert [c.type for c in shows.content] == ["text", "image"]
    assert [c.type for c in plain.content] == ["text"]


def test_message_dict_keeps_zero_values():
    m = Message(role="tool", tool_call_id="c1", content="ok", duration_ms=0)
    assert m.to_dict()["duration_ms"] == 0
    assert Message.from_dict(m.to_dict()).duration_ms == 0
    assert "is_error" not in m.to_dict() and "images" not in m.to_dict()


async def test_a_cancelled_kill_is_finished_by_close(workspace):
    k = Kernel(workspace)
    await k.execute("1")
    proc = k._proc
    task = asyncio.create_task(k.kill())
    await asyncio.sleep(0)  # the kill signal is sent; now cancel it while it waits
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await k.close()
    assert proc.returncode is not None  # reaped, not leaked
