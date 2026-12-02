"""MCP tool layer: built-in workspace server, kernel, Code Mode bridge."""

from __future__ import annotations

import asyncio

import anyio

from toolloom.tools.builtin import create_server
from toolloom.tools.hub import ServerSpec, ToolHub
from toolloom.tools.kernel import Kernel

from .conftest import calc_server, gone, read_pid, sleep_cmd


async def make_hub(workspace):
    hub = ToolHub()
    kernel = Kernel(workspace, call_tool=hub.call_code, tool_index=hub.code_index)
    await hub.add(ServerSpec(name="workspace", mode="direct", prefix=False, timeout=0,
                             instance=create_server(workspace, kernel)))
    await hub.add(ServerSpec(name="calc", instance=calc_server()))
    return hub, kernel


async def test_only_builtin_tools_are_sent_to_the_model(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        assert sorted(t.name for t in hub.tool_specs()) == ["edit", "python", "read", "write"]
        assert "mcp.calc.add(a: int, b: int)" in hub.code_api_doc()
    finally:
        await hub.close()
        await kernel.close()


async def test_read_write_edit_roundtrip(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        out = await hub.call("write", {"path": "pkg/a.py", "content": "x = 1\ny = 2\n"})
        assert not out.is_error and "Created" in out.text
        out = await hub.call("read", {"path": "pkg/a.py"})
        assert out.text == "1\tx = 1\n2\ty = 2"
        out = await hub.call("edit", {"path": "pkg/a.py", "old_string": "y = 2", "new_string": "y = 3"})
        assert not out.is_error
        assert (workspace / "pkg/a.py").read_text() == "x = 1\ny = 3\n"
        out = await hub.call("edit", {"path": "pkg/a.py", "old_string": "nope", "new_string": "z"})
        assert out.is_error and "not found" in out.text
        out = await hub.call("read", {"path": "pkg"})
        assert out.text == "a.py"
        out = await hub.call("read", {"path": "missing.txt"})
        assert out.is_error
        out = await hub.call("nonexistent", {})
        assert out.is_error and "Available tools" in out.text
    finally:
        await hub.close()
        await kernel.close()


async def test_edit_requires_unique_match(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        (workspace / "f.txt").write_text("a\na\n")
        out = await hub.call("edit", {"path": "f.txt", "old_string": "a", "new_string": "b"})
        assert out.is_error and "2 times" in out.text
        out = await hub.call("edit", {"path": "f.txt", "old_string": "a", "new_string": "b",
                                      "replace_all": True})
        assert not out.is_error and (workspace / "f.txt").read_text() == "b\nb\n"
        (workspace / "g.txt").write_text("x\nkeep\nx\n")
        out = await hub.call("edit", {"path": "g.txt", "old_string": "x", "new_string": "y",
                                      "replace_all": True})
        assert "2 replacement(s) at lines 1, 3" in out.text
        out = await hub.call("edit", {"path": "g.txt", "old_string": "keep", "new_string": "k"})
        assert "1 replacement(s) at line 2" in out.text
    finally:
        await hub.close()
        await kernel.close()


async def test_kernel_state_persists_and_echoes_last_expression(workspace):
    k = Kernel(workspace)
    try:
        assert await k.execute("x = 20") == ("", False)
        assert await k.execute("x + 1") == ("21\n", False)
        out, err = await k.execute("import os\nprint(os.getcwd())")
        assert out.strip() == str(workspace.resolve()) and not err
        out, err = await k.execute("1/0")
        assert err and "ZeroDivisionError" in out and "_kernel_child" not in out
        out, err = await k.execute("r = sh('echo from-shell'); r.code")
        assert out == "from-shell\n0\n" and not err
        out, err = await k.execute("import subprocess; subprocess.run(['echo', 'child'])")
        assert "child" in out
        out, _ = await k.execute("import asyncio\nawait asyncio.sleep(0)\n'async ok'")
        assert "'async ok'" in out
    finally:
        await k.close()


async def test_kernel_timeout_interrupts_and_keeps_state(workspace):
    k = Kernel(workspace)
    try:
        await k.execute("keep = 1")
        await k.execute(f"job = bg({sleep_cmd(30)!r}, name='server')")
        out, err = await k.execute("print('before', flush=True)\nimport time\ntime.sleep(30)",
                                   timeout=1.5)
        assert err and "before" in out and "timed out" in out and "were kept" in out
        out, err = await k.execute("'keep' in globals(), job.alive")
        assert out == "(True, True)\n"  # a slow cell no longer takes down a dev server
        await k.execute("job.stop()")
    finally:
        await k.close()


async def test_kernel_reports_the_files_a_cell_changes(workspace):
    import os

    (workspace / "old.txt").write_text("x")
    (workspace / "read.txt").write_text("x")
    k = Kernel(workspace)
    try:
        code = (
            "import os, pathlib\nopen('a.txt', 'w').write('1')\n"
            "pathlib.Path('b.txt').write_text('2')\nopen('read.txt').read()\n"
            "os.rename('old.txt', 'new.txt')\nsh('echo x> shell.txt')"
        )
        out, failed = await k.execute(code)
        assert not failed, out
        names = {os.path.basename(p) for p in k.take_touched()}
        # Python's own writes, removes and renames; not reads, not subprocesses
        assert names == {"a.txt", "b.txt", "old.txt", "new.txt"}
        assert k.take_touched() == set()  # taken once
    finally:
        await k.close()


async def test_kernel_timeout_kills_a_cell_that_ignores_the_interrupt(workspace):
    k = Kernel(workspace)
    try:
        await k.execute("keep = 1")
        stubborn = (
            "import time\nend = time.time() + 30\nwhile time.time() < end:\n"
            "    try:\n        time.sleep(0.05)\n    except KeyboardInterrupt:\n        pass"
        )
        out, err = await k.execute(stubborn, timeout=1)
        assert err and "kernel was restarted" in out
        out, err = await k.execute("'keep' in globals()")
        assert out == "False\n"
    finally:
        await k.close()


async def test_kernel_cancel_interrupts_but_keeps_state(workspace):
    k = Kernel(workspace)
    try:
        await k.execute("keep = 41")
        task = asyncio.create_task(k.execute("import time\ntime.sleep(30)"))
        await asyncio.sleep(1.0)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        out, _ = await k.execute("keep + 1")
        assert out == "42\n"
    finally:
        await k.close()


async def test_kernel_holds_lock_until_interrupt_finishes(workspace):
    """An anyio cancel scope (how the MCP server cancels a request) re-cancels every
    await; the next cell must still wait for the interrupt and keep kernel state."""
    k = Kernel(workspace)
    try:
        await k.execute("keep = 41")
        slow = ("import time\ntry:\n    time.sleep(30)\n"
                "except KeyboardInterrupt:\n    time.sleep(1)\n    raise")
        scopes: list[anyio.CancelScope] = []

        async def run():
            with anyio.CancelScope() as scope:
                scopes.append(scope)
                await k.execute(slow)

        task = asyncio.create_task(run())
        await asyncio.sleep(1.0)
        scopes[0].cancel()
        await task
        out, failed = await k.execute("keep + 1")
        assert out == "42\n" and not failed
    finally:
        await k.close()


async def test_code_mode_accepts_positional_args_in_signature_order(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        out = await hub.call("python", {"code": "mcp.calc.add(2, 3), mcp.calc.add(2, b=5)"})
        assert not out.is_error and out.text.strip() == "(5, 7)"
        out = await hub.call("python", {"code": "try:\n    mcp.calc.fail('pos-boom')\n"
                                                "except ToolError as e:\n    print('caught', e)"})
        assert "caught" in out.text and "pos-boom" in out.text
        out = await hub.call("python", {"code": "mcp.calc.add(1, 2, 3)"})
        assert out.is_error and "takes 2 positional" in out.text and "['a', 'b']" in out.text
        out = await hub.call("python", {"code": "mcp.calc.add(1, a=2)"})
        assert out.is_error and "multiple values for argument 'a'" in out.text
    finally:
        await hub.close()
        await kernel.close()


async def test_code_mode_calls_mcp_tools_from_python(workspace):
    hub, kernel = await make_hub(workspace)
    try:
        out = await hub.call("python", {"code": "total = sum(mcp.calc.add(a=i, b=i) for i in range(4))\ntotal"})
        assert not out.is_error and out.text.strip() == "12"
        out = await hub.call("python", {"code": "try:\n    mcp.calc.fail(reason='boom')\n"
                                                "except ToolError as e:\n    print('caught', e)"})
        assert "caught" in out.text and "boom" in out.text
        out = await hub.call("python", {"code": "mcp.calc.nope()"})
        assert out.is_error and "Available" in out.text
        out = await hub.call("python", {"code": "dir(mcp)"})
        assert "calc" in out.text
    finally:
        await hub.close()
        await kernel.close()


async def test_toolbox_modules_are_importable(workspace):
    tools = workspace / ".toolloom" / "tools"
    tools.mkdir(parents=True)
    (tools / "greet.py").write_text('"""Say hello."""\ndef hi(n):\n    return f"hi {n}"\n')
    k = Kernel(workspace, extra_paths=[tools])
    try:
        out, err = await k.execute("import greet; greet.hi('bob')")
        assert out == "'hi bob'\n" and not err
    finally:
        await k.close()


async def test_stdio_mcp_server_connection(workspace, tmp_path):
    script = tmp_path / "srv.py"
    script.write_text(
        "from mcp.server.fastmcp import FastMCP\n"
        "s = FastMCP('echo')\n"
        "@s.tool()\n"
        "def shout(text: str) -> str:\n"
        "    '''Upper-case text.'''\n"
        "    return text.upper()\n"
        "s.run('stdio')\n"
    )
    import sys

    hub = ToolHub()
    try:
        await hub.add(ServerSpec(name="echo", command=sys.executable, args=[str(script)],
                                 mode="direct"))
        assert [t.name for t in hub.tool_specs()] == ["echo__shout"]
        out = await hub.call("echo__shout", {"text": "hey"})
        assert out.text == "HEY"
    finally:
        await hub.close()


async def test_sh_timeout_returns_partial_output_and_kills_the_tree(workspace):
    """A sh() timeout (or the kernel being killed) stops the command and everything it
    started; sh() returns a failed result with the output so far instead of raising."""
    first, second = workspace / "first.pid", workspace / "second.pid"
    k = Kernel(workspace)
    try:
        command = "echo partial&& " + sleep_cmd(7.31, first) + "&& echo late"
        out, failed = await k.execute(f"r = sh({command!r}, timeout=1)\nprint(r.ok)")
        assert not failed
        assert "partial" in out and "timed out after 1s" in out and "late" not in out
        assert out.strip().endswith("False")
        assert await gone(await read_pid(first))

        command = sleep_cmd(7.32, second) + "&& echo x"
        out, failed = await k.execute(f"sh({command!r})", timeout=1)
        assert failed and "timed out" in out
        # killed with the kernel, though in its own group
        assert await gone(await read_pid(second))
        assert not list(k._tmp.glob("sh-*"))
    finally:
        await k.close()
