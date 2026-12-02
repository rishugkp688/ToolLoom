"""ToolLoom as a subagent: the agent MCP server, follow-ups, depth limit, self-nesting."""

from __future__ import annotations

import re

from mcp.shared.memory import create_connected_server_and_client_session

from toolloom.interfaces.mcp_agent import SUBAGENT_PROMPT, create_agent_server
from toolloom.llm.fake import call
from toolloom.llm.types import Message, ProviderError, ToolCall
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
        assert "files created/modified: notes.txt" in report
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
        # The same structured outcome delegate_parallel gives, not a bare tool error.
        out = bad.structuredContent
        assert out["status"] == "failed" and out["error"]["stage"] == "start"
        assert "next step:" in _text(bad)
        missing = await client.call_tool("delegate", {"task": "x", "workspace_dir": "missing"})
        assert missing.isError and missing.structuredContent["status"] == "failed"
        assert "is not a folder" in missing.structuredContent["error"]["message"]


async def test_delegate_step_limit_and_depth(make_runtime, workspace):
    rt = make_runtime([call("read", "r1", path="."), call("read", "r2", path=".")])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        report = _text(await client.call_tool("delegate", {"task": "loop", "max_steps": 1}))
        assert "status: stopped: step limit" in report
        rt.fake.queue(call("read", "r3", path="."), "Read the folder; nothing else left.")
        out = (await client.call_tool("delegate", {"task": "go", "max_steps": 1})).structuredContent
        # The step limit still ends with a progress report, and the wrap-up turn's own
        # tool call is recorded but never run.
        assert out["status"] == "stopped" and out["report"] == "Read the folder; nothing else left."
        assert out["work"]["steps"] == 1  # the wrap-up report isn't counted as a step
        msgs = rt.live[out["session_id"]].session.messages
        assert msgs[-2].content.startswith("[Step limit reached")
        assert msgs[-1].role == "assistant"
    assert rt.config.agent.max_steps == 200  # the per-call cap doesn't leak

    deep = create_agent_server(make_runtime(), workspace, depth=2, max_depth=2)
    async with create_connected_server_and_client_session(deep._mcp_server) as client:
        for tool, args in (("delegate", {"task": "x"}), ("delegate_parallel", {"tasks": ["x"]})):
            result = await client.call_tool(tool, args)
            assert result.isError and "depth limit" in _text(result)


async def test_report_and_transcript_distinguish_failed_edits_and_reused_ids(make_runtime, workspace):
    rt = make_runtime([
        call("write", "call_0", path="saved.txt", content="ok"),
        call("edit", "call_0", path="missing.txt", old_string="a", new_string="b"), "done",
    ])
    server = create_agent_server(rt, workspace)
    try:
        async with create_connected_server_and_client_session(server._mcp_server) as client:
            report = _text(await client.call_tool("delegate", {"task": "edit"}))
            assert report.split("files created/modified: ")[1].split("\n")[0] == "saved.txt"
            log = _text(await client.call_tool("transcript", {"session_id": _sid(report)}))
            assert "Created saved.txt" in log and "missing.txt does not exist" in log
    finally:
        await rt.aclose()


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
    assert "'status': 'completed'" in result["content"]  # Code Mode gets the outcome dict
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
        assert not result.isError
        outcomes = result.structuredContent["result"]  # a list, one outcome per task
        reports = [c.text for c in result.content]  # and one text block each
        assert len(reports) == 2
        assert "echo: first" in reports[0] and "echo: second" in reports[1]
        assert [o["report"] for o in outcomes] == ["echo: first", "echo: second"]
        sids = [_sid(r) for r in reports]
        assert sids == [o["session_id"] for o in outcomes] and len(set(sids)) == 2
        assert rt.store.load(sids[0]).workspace == (workspace / "a").resolve()

        bad = await client.call_tool("delegate_parallel", {"tasks": ["x"], "workspace_dirs": []})
        assert bad.isError and "one entry per task" in _text(bad)


async def test_delegate_defaults_to_the_callers_workspace(make_runtime, workspace, tmp_path):
    """A shared agent server works in the calling session's folder, not its own."""
    server_dir = tmp_path / "server"
    server_dir.mkdir()
    sub = make_runtime([call("write", "w1", path="out.txt", content="hi\n"), "wrote it"])
    parent = make_runtime(
        [
            call("python", "p1", code=(
                "r = mcp.toolloom.delegate(task='write out.txt')\n"
                "print(r)\n"
                "print(mcp.toolloom.delegate_parallel(tasks=['a', 'b'], "
                "workspace_dirs=['sub', 'sub']))"
            )),
            "done",
        ],
        servers=[ServerSpec(name="toolloom", instance=create_agent_server(sub, server_dir))],
    )
    (workspace / "sub").mkdir()
    live = await parent.open(workspace=workspace)
    events = await collect(live.run("delegate"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert not result["is_error"], result["content"]
    assert (workspace / "out.txt").read_text() == "hi\n"
    assert not (server_dir / "out.txt").exists()
    # Code Mode gets a list from delegate_parallel, and relative workspace_dirs resolve
    # against the caller's folder
    last = result["content"].strip().splitlines()[-1]
    assert last.startswith("[") and last.endswith("]")
    sids = re.findall(r"'session_id': '([^']+)'", result["content"])
    assert len(sids) == 3
    assert {sub.store.load(s).workspace for s in sids[1:]} == {(workspace / "sub").resolve()}
    await parent.aclose()
    await sub.aclose()


async def test_delegate_returns_a_structured_outcome(make_runtime, workspace):
    rt = make_runtime([
        call("write", "w1", path="a.txt", content="x"),
        call("write", "w2", path=str(workspace / "sub" / "b.txt"), content="y"),
        call("python", "p1", code="print(open('a.txt').read())"),
        call("python", "p2", code="1/0"),
        "Wrote a.txt and checked it.",
    ])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate", {"task": "write a.txt"})
        assert not result.isError
        out = result.structuredContent
        assert out["status"] == "completed" and out["error"] is None
        assert out["report"] == "Wrote a.txt and checked it."
        assert out["files_changed"] == ["a.txt", "sub/b.txt"]  # relative to the workspace
        assert [(c["call_id"], c["ok"]) for c in out["commands"]] == [("p1", True), ("p2", False)]
        assert out["work"]["tool_calls"] == 4 and out["work"]["tool_errors"] == 1
        text = _text(result)
        assert "[p1] ok: print(open('a.txt').read())" in text and "[p2] error: 1/0" in text
    await rt.aclose()


async def test_agent_can_report_that_the_goal_was_not_met(make_runtime, workspace):
    rt = make_runtime([
        "The tests require two different outputs for the same input.\n\n"
        "**OUTCOME: blocked: test_contract.py contradicts itself**",
    ])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate", {"task": "make CI green"})
        assert not result.isError  # a finished run with an answer, not a failure
        out = result.structuredContent
        assert out["status"] == "blocked" and out["stop_reason"] == "end_turn"
        assert out["blocker"] == "test_contract.py contradicts itself"
        assert out["report"] == "The tests require two different outputs for the same input."
        assert "status: blocked: test_contract.py contradicts itself" in _text(result)
        assert "OUTCOME:" in rt.fake.requests[0]["system"]  # the agent is told how to say so

        rt.fake.queue("Done, all green.\nOUTCOME: done")
        out = (await client.call_tool("delegate", {"task": "again"})).structuredContent
        assert out["status"] == "completed" and out["blocker"] is None
        assert out["report"] == "Done, all green."

        rt.fake.queue("No verdict line at all.")  # models that skip the line still complete
        out = (await client.call_tool("delegate", {"task": "again"})).structuredContent
        assert out["status"] == "completed" and out["report"] == "No verdict line at all."
    await rt.aclose()


async def test_failed_delegation_is_an_error_with_a_diagnosis(make_runtime, workspace, monkeypatch):
    monkeypatch.delenv("FAKE_KEY", raising=False)
    rt = make_runtime([ProviderError("fake HTTP 401: Unauthorized", status=401)])
    rt.config.providers["fake"] = {"type": "openai", "api_key_env": "FAKE_KEY"}
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate", {"task": "build it"})
        assert result.isError  # the MCP call worked, but the delegation failed
        out = result.structuredContent
        assert out["status"] == "failed" and out["work"]["steps"] == 0
        err = out["error"]
        assert err["stage"] == "model_call" and err["provider"] == "fake"
        assert err["code"] == "auth" and err["http_status"] == 401
        assert err["retryable"] is False
        assert "FAKE_KEY is not set" in err["hint"] and "Set FAKE_KEY " in err["hint"]
        assert "restart" in err["hint"]
        text = _text(result)
        assert "status: failed" in text and "error: auth at model_call" in text
        assert "next step: fake rejected the credentials" in text

        rt.fake.queue(ProviderError("fake HTTP 503: busy", status=503, retryable=True))
        err = (await client.call_tool("delegate", {"task": "x"})).structuredContent["error"]
        assert err["code"] == "server" and err["retryable"] is True
    await rt.aclose()


def test_provider_error_codes():
    assert ProviderError("x", status=403).code == "auth"
    assert ProviderError("x", status=429).code == "rate_limit"
    assert ProviderError("prompt is too long", status=400).code == "context_overflow"
    assert ProviderError("x", status=404).code == "not_found"
    unsupported = 'HTTP 400: {"message":"Model \\"m\\" is not supported","code":"unsupported_model"}'
    assert ProviderError(unsupported, status=400).code == "not_found"
    assert ProviderError("x", status=502).code == "server"
    assert ProviderError("x", status=422).code == "bad_request"
    assert ProviderError("x").code == "provider"
    assert ProviderError("x", code="connection").code == "connection"


async def test_code_mode_raises_on_a_failed_delegation(make_runtime, workspace):
    sub = make_runtime([ProviderError("fake HTTP 401: Unauthorized", status=401)])
    parent = make_runtime(
        [call("python", "p1", code='r = mcp.toolloom.delegate(task="x")\nprint("unreached")'),
         "done"],
        servers=[ServerSpec(name="toolloom", instance=create_agent_server(sub, workspace))],
    )
    live = await parent.open(workspace=workspace)
    events = await collect(live.run("delegate"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["is_error"] and "unreached" not in result["content"]
    assert "next step: fake rejected the credentials" in result["content"]
    await parent.aclose()
    await sub.aclose()


async def test_unexpected_failure_still_returns_an_outcome(make_runtime, workspace):
    rt = make_runtime([RuntimeError("adapter bug")])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate", {"task": "x"})
        assert result.isError
        out = result.structuredContent
        assert out["status"] == "failed" and out["session_id"]
        err = out["error"]
        assert err["stage"] == "agent" and err["code"] == "internal"
        assert "RuntimeError: adapter bug" in err["message"] and err["provider"] is None
        assert "error: internal at agent (retryable: no)" in _text(result)

        bad = await client.call_tool(
            "delegate_parallel", {"tasks": ["x"], "workspace_dirs": ["missing"]}
        )
        start = bad.structuredContent["result"][0]["error"]
        assert set(start) == set(err) and start["stage"] == "start"
    await rt.aclose()


async def test_files_changed_from_python_are_reported(make_runtime, workspace):
    (workspace / "old.txt").write_text("bye")
    (workspace / "node_modules").mkdir()
    rt = make_runtime([
        call("python", "p1", code=(
            "import os\nopen('made.txt', 'w').write('hi')\nos.remove('old.txt')\n"
            "open('node_modules/skip.js', 'w').write('x')\nsh('echo y> shell.txt')"
        )),
        call("write", "w1", path="./made.txt", content="hi again"),
        "done",
    ])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        out = (await client.call_tool("delegate", {"task": "x"})).structuredContent
        assert out["files_changed"] == ["made.txt", "shell.txt"]  # not node_modules/
        assert out["files_deleted"] == ["old.txt"]
    await rt.aclose()


async def test_parallel_delegations_keep_their_file_changes_apart(make_runtime, workspace):
    (workspace / "a").mkdir()

    def reply(messages, tools):
        task = next(m.content for m in messages if m.role == "user")
        done = any(m.role == "tool" for m in messages)
        if task == "write":
            return "wrote" if done else call("python", "p1", code="open('x.txt','w').write('x')")
        return "looked" if done else call("python", "p2", code="import time; time.sleep(1)")

    rt = make_runtime([reply] * 4)
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool(
            "delegate_parallel", {"tasks": ["write", "look"], "workspace_dirs": ["a", "."]}
        )
        writer, reader = result.structuredContent["result"]
        assert writer["files_changed"] == ["x.txt"]
        assert reader["report"] == "looked" and reader["files_changed"] == []
    await rt.aclose()


async def test_parallel_delegations_in_one_folder_get_their_own_python_files(
    make_runtime, workspace
):
    # "early" finishes while "late" is still running, after late wrote files from python
    # (claimed when that call ended) and while late's second cell is writing more
    # (excluded because that call is still open). Neither is credited to "early".
    cells = {
        "late": ["open('late1.txt','w').write('1')",
                 "import time\nopen('late2.txt','w').write('2')\ntime.sleep(3)"],
        "early": ["import time\ntime.sleep(1.5)\nopen('early.txt','w').write('e')"],
    }

    def reply(messages, tools):
        task = next(m.content for m in messages if m.role == "user")
        ran = sum(m.role == "tool" for m in messages)
        todo = cells[task]
        return call("python", f"{task}{ran}", code=todo[ran]) if ran < len(todo) else task

    rt = make_runtime([reply] * 5)
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool("delegate_parallel", {"tasks": ["late", "early"]})
        late, early = result.structuredContent["result"]
        assert early["files_changed"] == ["early.txt"]
        assert late["files_changed"] == ["late1.txt", "late2.txt"]
    await rt.aclose()


async def test_idle_subagent_sessions_are_closed(make_runtime, workspace, monkeypatch):
    import asyncio

    monkeypatch.setenv("TOOLLOOM_SUBAGENT_IDLE", "0.2")
    rt = make_runtime([call("python", "p1", code="x = 1"), "done"])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        out = (await client.call_tool("delegate", {"task": "x"})).structuredContent
        sid = out["session_id"]
        assert sid in rt.live  # kept warm for a follow-up at first
        await asyncio.sleep(2)
        assert sid not in rt.live  # its kernel (and folder lock) went with it
        rt.fake.queue("resumed")
        again = (await client.call_tool("delegate", {"task": "more", "session_id": sid}))
        assert again.structuredContent["session_id"] == sid  # history still resumes
    await rt.aclose()


async def test_transcript_is_plain_text_and_instructions_name_the_defaults(make_runtime, workspace):
    rt = make_runtime(["hi"])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        init = await client.initialize()
        assert f"workspace {workspace.resolve()}" in init.instructions
        assert f"model {rt.gateway.default_model}" in init.instructions
        sid = (await client.call_tool("delegate", {"task": "x"})).structuredContent["session_id"]
        log = await client.call_tool("transcript", {"session_id": sid})
        assert log.structuredContent is None and _text(log).startswith("user: x")
    await rt.aclose()


async def test_transcript_only_reads_a_session_it_does_not_run(make_runtime, workspace):
    # A session another ToolLoom process is running, mid tool call: reading it must not
    # append "interrupted" results or anything else to its file.
    other = make_runtime()
    session = other.store.create(workspace)
    session.append(Message(role="user", content="go"))
    session.append(Message(role="assistant", tool_calls=[ToolCall("c1", "python", {"code": "1"})]))
    before = session.path.read_bytes()

    rt = make_runtime()
    rt.store = other.store
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        log = await client.call_tool("transcript", {"session_id": session.id})
        assert "(no result)" in _text(log)
    assert session.path.read_bytes() == before
    await rt.aclose()


async def test_eviction_spares_a_session_that_is_still_being_opened(
    make_runtime, workspace, monkeypatch
):
    import toolloom.interfaces.mcp_agent as mcp_agent

    monkeypatch.setattr(mcp_agent, "MAX_LIVE", 0)
    rt = make_runtime()
    server = create_agent_server(rt, workspace)
    opening = await rt.open(workspace=workspace)  # opened, not yet claimed by its delegation
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        out = (await client.call_tool("delegate", {"task": "x"})).structuredContent
    assert out["session_id"] not in rt.live  # idle delegations are still evicted
    assert rt.live.get(opening.id) is opening and opening.hub.connections
    await rt.aclose()


async def test_a_task_that_cannot_start_has_every_outcome_field(make_runtime, workspace):
    rt = make_runtime()
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        result = await client.call_tool(
            "delegate_parallel", {"tasks": ["ok", "bad"], "workspace_dirs": [".", "missing"]}
        )
    good, bad = result.structuredContent["result"]
    assert bad["status"] == "failed" and bad["error"]["stage"] == "start"
    assert set(bad) == set(good)
    await rt.aclose()


async def test_delegate_refuses_a_session_running_in_another_process(make_runtime, workspace):
    from toolloom.core.session import SessionStore

    rt = make_runtime(["done"])
    server = create_agent_server(rt, workspace)
    async with create_connected_server_and_client_session(server._mcp_server) as client:
        sid = _sid(_text(await client.call_tool("delegate", {"task": "first"})))
        other = SessionStore(rt.config.sessions_dir).claim(sid)  # e.g. the web UI's turn
        try:
            busy = await client.call_tool("delegate", {"task": "more", "session_id": sid})
            assert busy.isError and "another ToolLoom process" in _text(busy)
        finally:
            other.release()
        rt.fake.queue("ok")
        again = await client.call_tool("delegate", {"task": "more", "session_id": sid})
        assert not again.isError


def test_a_non_positive_idle_limit_falls_back_to_the_default(monkeypatch):
    from toolloom.interfaces import mcp_agent

    for bad in ("0", "-5", "soon"):
        monkeypatch.setenv("TOOLLOOM_SUBAGENT_IDLE", bad)
        assert mcp_agent._idle_seconds() == mcp_agent.IDLE_SECONDS
    monkeypatch.setenv("TOOLLOOM_SUBAGENT_IDLE", "0.2")
    assert mcp_agent._idle_seconds() == 0.2
