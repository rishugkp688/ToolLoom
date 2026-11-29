"""ToolLoom as a subagent: the agent MCP server, follow-ups, depth limit, self-nesting."""

from __future__ import annotations

from mcp.shared.memory import create_connected_server_and_client_session

from toolloom.interfaces.mcp_agent import SUBAGENT_PROMPT, create_agent_server
from toolloom.llm.fake import call
from toolloom.tools.hub import ServerSpec

from .conftest import collect


def _text(result) -> str:
    return "\n".join(c.text for c in result.content if c.type == "text")


def _sid(report: str) -> str:
    return next(line for line in report.splitlines() if line.startswith("session_id:")).split()[1]


async def test_delegate_reports_and_continues(make_runtime, workspace):
    rt = make_runtime([
        call("write", "w1", path="notes.txt", content="hello\n"),
        "Wrote notes.txt; read it back and it says hello.",
    ])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate", {"task": "write hello to notes.txt"})
        report = _text(result)
        assert not result.isError
        assert report.startswith("Wrote notes.txt")
        assert "status: completed" in report
        assert "files written/edited: notes.txt" in report
        assert "1 tool calls" in report
        assert (workspace / "notes.txt").read_text() == "hello\n"
        assert SUBAGENT_PROMPT in rt.fake.requests[0]["system"]

        sid = _sid(report)
        rt.fake.queue("Still says hello.")
        follow = _text(await client.call_tool("delegate", {"task": "check it", "session_id": sid}))
        assert _sid(follow) == sid
        users = [m.content for m in rt.live[sid].session.messages if m.role == "user"]
        assert users == ["write hello to notes.txt", "check it"]

        log = _text(await client.call_tool("transcript", {"session_id": sid}))
        assert "write [w1]: notes.txt" in log and "check it" in log
        full = _text(await client.call_tool("transcript", {"session_id": sid, "call_id": "w1"}))
        assert "notes.txt" in full

        bad = await client.call_tool("delegate", {"task": "x", "session_id": "nope"})
        assert bad.isError and "unknown session_id" in _text(bad)


async def test_delegate_step_limit_and_depth(make_runtime, workspace):
    rt = make_runtime([call("read", "r1", path="."), call("read", "r2", path=".")])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        report = _text(await client.call_tool("delegate", {"task": "loop", "max_steps": 1}))
        assert "status: stopped: step limit" in report
    assert rt.config.agent.max_steps == 200  # the per-call cap doesn't leak

    deep = create_agent_server(make_runtime(), workspace, depth=2, max_depth=2)
    async with create_connected_server_and_client_session(deep._mcp_server) as client:
        for tool, args in (("delegate", {"task": "x"}), ("delegate_parallel", {"tasks": ["x"]})):
            result = await client.call_tool(tool, args)
            assert result.isError and "depth limit" in _text(result)


async def test_toolloom_delegates_to_itself_through_code_mode(make_runtime, workspace):
    sub = make_runtime(["sub-agent finished: 42"])
    parent = make_runtime(
        [
            call("python", "p1", code='print(mcp.toolloom.delegate(task="compute the answer"))'),
            "done",
        ],
        servers=[ServerSpec(name="toolloom", instance=create_agent_server(sub, workspace))],
    )
    live = await parent.open(workspace=workspace)
    events = await collect(live.run("ask your subagent"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert not result["is_error"], result["content"]
    assert "sub-agent finished: 42" in result["content"]
    assert "status: completed" in result["content"]
    await parent.aclose()
    await sub.aclose()


async def test_delegate_parallel(make_runtime, workspace):
    rt = make_runtime()  # an empty script echoes each task back
    (workspace / "a").mkdir()
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool(
            "delegate_parallel", {"tasks": ["first", "second"], "workspace_dirs": ["a", "."]}
        )
        out = _text(result)
        assert not result.isError
        one, two = out.split("## task 2")
        assert "echo: first" in one and "echo: second" in two
        sids = [line.split()[1] for line in out.splitlines() if line.startswith("session_id:")]
        assert len(set(sids)) == 2
        assert rt.store.load(sids[0]).workspace == (workspace / "a").resolve()

        bad = await client.call_tool("delegate_parallel", {"tasks": ["x"], "workspace_dirs": []})
        assert bad.isError and "one entry per task" in _text(bad)
