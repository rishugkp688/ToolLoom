"""Agent loop, sessions and context management (fake provider, real MCP + kernel)."""

from __future__ import annotations

import asyncio

import pytest

from toolloom.config import Config
from toolloom.core.context import ContextConfig
from toolloom.core.session import SessionStore
from toolloom.llm.fake import call
from toolloom.llm.types import Message, ProviderError

from .conftest import collect


async def test_tool_loop_persists_transcript(make_runtime, workspace):
    rt = make_runtime([
        call("python", "c1", code="mcp.calc.add(a=2, b=3)"),
        lambda msgs, tools: Message(role="assistant", content=f"result was {msgs[-1].content.strip()}"),
    ])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("add 2 and 3"))
    kinds = [e["type"] for e in events]
    assert kinds[0] == "user" and kinds[-1] == "done"
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["content"].strip() == "5" and not result["is_error"]
    assert events[-2]["message"]["content"] == "result was 5"

    # The transcript is valid and complete after reload.
    sid = live.id
    await rt.aclose()
    session = SessionStore(rt.config.sessions_dir).load(sid)
    roles = [m.role for m in session.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert session.messages[2].tool_call_id == "c1"
    assert session.meta["title"] == "add 2 and 3"


async def test_tools_sent_to_model_are_mcp_builtin_only(make_runtime, workspace):
    rt = make_runtime(["hi"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("hello"))
    request = rt.fake.requests[0]
    assert sorted(t.name for t in request["tools"]) == ["edit", "python", "read", "write"]
    assert "mcp.calc.add" in request["system"]  # Code Mode API is documented
    await rt.aclose()


async def test_tool_errors_are_fed_back_not_raised(make_runtime, workspace):
    rt = make_runtime([call("read", "c1", path="nope.txt"), call("bogus", "c2"), "ok"])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("go"))
    results = [e for e in events if e["type"] == "tool_result"]
    assert all(r["is_error"] for r in results)
    assert events[-1]["stop_reason"] == "end_turn"
    await rt.aclose()


async def test_large_output_is_spilled_to_file(make_runtime, workspace):
    cfg_rt = make_runtime([call("python", "c1", code="print('x' * 50000)"), "done"])
    cfg_rt.config.context.max_tool_output_chars = 1000
    live = await cfg_rt.open(workspace=workspace)
    events = await collect(live.run("go"))
    content = next(e for e in events if e["type"] == "tool_result")["content"]
    assert len(content) < 2000 and "saved at .toolloom/outputs/" in content
    saved = list((workspace / ".toolloom" / "outputs").iterdir())
    assert len(saved) == 1 and len(saved[0].read_text()) > 50000
    await cfg_rt.aclose()


async def test_cancel_mid_tool_leaves_valid_transcript(make_runtime, workspace):
    rt = make_runtime([call("python", "c1", code="import time; time.sleep(30)")])
    live = await rt.open(workspace=workspace)

    async def consume():
        async for _ in live.run("sleep"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(1.5)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    last = live.session.messages[-1]
    assert last.role == "tool" and last.tool_call_id == "c1" and last.is_error
    await rt.aclose()


async def test_crash_after_recording_tool_calls_still_records_their_results(make_runtime, workspace):
    rt = make_runtime([call("python", "c1", code="1"), "unused"])
    live = await rt.open(workspace=workspace)

    def broken(*_args):
        raise RuntimeError("calibration bug")

    live.agent.context.calibrate = broken
    with pytest.raises(RuntimeError, match="calibration bug"):
        await collect(live.run("go"))
    last = live.session.messages[-1]
    assert last.role == "tool" and last.tool_call_id == "c1" and last.is_error
    assert last.content == "[not run: internal error (RuntimeError)]"
    on_disk = live.session.path.read_text()
    assert '"tool_call_id": "c1"' in on_disk  # recorded in the transcript, not only in memory
    await rt.aclose()


async def test_steering_injects_user_message_between_steps(make_runtime, workspace):
    rt = make_runtime([call("python", "c1", code="1"), "after steer"])
    live = await rt.open(workspace=workspace)
    seen = []
    async for ev in live.run("start"):
        seen.append(ev)
        if ev["type"] == "tool_start":
            live.agent.steer("also do this")
    users = [e for e in seen if e["type"] == "user"]
    assert [u["content"] for u in users] == ["start", "also do this"]
    assert seen[-2]["message"]["content"] == "after steer"
    second = rt.fake.requests[1]["messages"]
    assert [m.role for m in second[-2:]] == ["tool", "user"]
    assert second[-1].content == "also do this"
    await rt.aclose()


async def test_skills_toolbox_and_agents_md_in_prompt(make_runtime, workspace, tmp_path):
    skill = workspace / ".claude" / "skills" / "pdf"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: >\n  Work with PDF files\n  of any kind.\n---\nbody\n")
    (workspace / ".toolloom" / "tools").mkdir(parents=True)
    (workspace / ".toolloom" / "tools" / "csvkit2.py").write_text('"""Fast CSV helpers."""\n')
    (workspace / "AGENTS.md").write_text("Always use tabs.")
    rt = make_runtime(["ok"])
    live = await rt.open(workspace=workspace)
    prompt = live.system_prompt()
    assert "- pdf: Work with PDF files of any kind." in prompt
    assert "import csvkit2  # Fast CSV helpers." in prompt
    assert "Always use tabs." in prompt
    await rt.aclose()


def responder(answer_prefix="answer"):
    """Summarisation requests carry no tools; everything else gets a long answer."""
    count = {"n": 0}

    def reply(messages, tools):
        if not tools:
            return Message(role="assistant", content="## Goal\nsummarised")
        count["n"] += 1
        return Message(role="assistant", content=f"{answer_prefix} {count['n']} " + "word " * 400)

    return reply


async def test_auto_compaction_summarises_old_turns(make_runtime, workspace, tmp_path):
    cfg = Config(home=tmp_path / "h2")
    cfg.context = ContextConfig(compact_at=0.5, keep_recent_fraction=0.2, prune_at=0.99,
                                reserve_output_tokens=0)
    rt = make_runtime(window=3000, config=cfg)
    rt.fake.replies = [responder()] * 20
    live = await rt.open(workspace=workspace)
    events = []
    for i in range(5):
        events += await collect(live.run(f"question {i} " + "word " * 400))
    assert any(e["type"] == "compaction" for e in events)
    assert live.session.compaction.summary == "## Goal\nsummarised"
    view = live.agent.context.view()
    assert view[0].role == "user" and "<context-summary>" in view[0].content
    assert view[1].role in ("user", "assistant")
    final_request = rt.fake.requests[-1]
    sent = " ".join(m.content for m in final_request["messages"])
    assert "question 0" not in sent and "question 4" in sent
    assert live.agent.context.tokens("", view) < 3000
    # Compaction survives reload.
    sid = live.id
    await rt.aclose()
    assert SessionStore(cfg.sessions_dir).load(sid).compaction.summary == "## Goal\nsummarised"


async def test_prune_replaces_old_tool_outputs(make_runtime, workspace, tmp_path):
    cfg = Config(home=tmp_path / "h3")
    cfg.context = ContextConfig(prune_at=0.3, compact_at=10, protect_recent_tool_tokens=300,
                                max_tool_output_chars=100_000)
    replies = []
    for i in range(4):
        replies += [call("python", f"c{i}", code=f"print('{i}' * 3000)"), f"done {i}"]
    rt = make_runtime(replies, window=10_000, config=cfg)
    live = await rt.open(workspace=workspace)
    for i in range(4):
        await collect(live.run(f"step {i}"))
    assert live.session.pruned
    view = live.agent.context.view()
    tool_msgs = [m for m in view if m.role == "tool"]
    assert "pruned" in tool_msgs[0].content
    assert "pruned" not in tool_msgs[-1].content
    await rt.aclose()


async def test_auto_compaction_when_the_newest_message_alone_is_over_budget(
    make_runtime, workspace, tmp_path
):
    """Each message is bigger than the kept tail (keep_recent_fraction of the window):
    auto-compaction must still summarise the older turns instead of doing nothing."""
    cfg = Config(home=tmp_path / "h3")
    cfg.context = ContextConfig(compact_at=0.5, keep_recent_fraction=0.1, prune_at=0.99,
                                reserve_output_tokens=0)
    rt = make_runtime(window=3000, config=cfg)
    rt.fake.replies = [responder()] * 20
    live = await rt.open(workspace=workspace)
    events = []
    for i in range(4):
        events += await collect(live.run(f"question {i} " + "word " * 500))  # ~600 tokens
    assert any(e["type"] == "compaction" and e["auto"] for e in events)
    sent = " ".join(m.content for m in rt.fake.requests[-1]["messages"])
    assert "question 0" not in sent and "question 3" in sent
    await rt.aclose()


async def test_context_overflow_error_triggers_compaction_and_retry(make_runtime, workspace):
    rt = make_runtime(["a1", "a2"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("one " * 200))
    await collect(live.run("two " * 200))
    rt.fake.queue(ProviderError("prompt is too long", status=400), "summary", "recovered")
    events = await collect(live.run("three"))
    assert any(e["type"] == "compaction" for e in events)
    assert events[-2]["message"]["content"] == "recovered"
    await rt.aclose()


async def test_session_repair_closes_dangling_tool_calls(tmp_path, workspace):
    store = SessionStore(tmp_path / "s")
    s = store.create(workspace)
    s.append(Message(role="user", content="x"))
    s.append(call("python", "c9", code="1"))
    loaded = store.load(s.id)
    assert loaded.messages[-1].role == "tool" and loaded.messages[-1].tool_call_id == "c9"


@pytest.mark.parametrize("partial", [b'{"type":', b'{"text":"\xe2\x82', b'{"type":"unknown"}'])
def test_repair_survives_repeated_loads_and_reused_call_ids(tmp_path, workspace, partial):
    store = SessionStore(tmp_path / "sessions")
    session = store.create(workspace)
    for text in ("first", "second"):
        session.append(Message(role="user", content=text))
        session.append(call("read", "call_0", path=text))
        if text == "first":
            session.append(Message(role="tool", tool_call_id="call_0", content="first result"))
    with session.path.open("ab") as fh:
        fh.write(partial)
    loaded = store.load(session.id)
    assert loaded.messages[-1].is_error and loaded.messages[-1].tool_call_id == "call_0"
    loaded.append(Message(role="user", content="after crash"))
    assert store.load(session.id).messages == loaded.messages


async def test_concurrent_resume_shares_a_single_session(make_runtime, workspace):
    rt = make_runtime()
    try:
        session = rt.store.create(workspace)
        a, b = await asyncio.gather(rt.open(session.id), rt.open(session.id))
        assert a is b
        await collect(a.run("first"))
        assert b.session.messages == rt.store.load(session.id).messages
    finally:
        await rt.aclose()


def test_store_only_opens_or_deletes_an_exact_session_id(tmp_path, workspace):
    store = SessionStore(tmp_path / "sessions")
    session = store.create(workspace)
    alias = f"other/{session.id}"
    with pytest.raises(KeyError):
        store.load(alias)
    store.delete(alias)
    store.delete(f"{session.id}.missing")
    assert store.load(session.id).id == session.id


async def test_repeated_call_ids_keep_both_spilled_files(make_runtime, workspace):
    rt = make_runtime(servers=[])
    live = await rt.open(workspace=workspace)
    live.agent.context.config.max_tool_output_chars = 40
    try:
        for char in "ab":
            rt.fake.queue(call("python", "call_0", code=f"print('{char}' * 100)"), "done")
            await collect(live.run(char))
        outputs = workspace / ".toolloom" / "outputs"
        assert sorted(p.read_text().strip() for p in outputs.iterdir()) == ["a" * 100, "b" * 100]
    finally:
        await rt.aclose()


async def test_stop_interrupts_the_running_cell(make_runtime, workspace):
    """Stopping a run must stop the cell in the kernel, not just the agent: the next
    python call runs at once and the kernel's state survives (KeyboardInterrupt)."""
    rt = make_runtime([
        call("python", "c1", code="x = 5\nimport time; time.sleep(30)"),
        call("python", "c2", code="print(x * 2)"),
        "done",
    ])
    live = await rt.open(workspace=workspace)

    async def consume():
        async for _ in live.run("sleep"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(1.5)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    loop = asyncio.get_running_loop()
    start = loop.time()
    await collect(live.run("again"))
    assert loop.time() - start < 10
    result = [m for m in live.session.messages if m.tool_call_id == "c2"]
    assert result[0].content.strip() == "10" and not result[0].is_error
    await rt.aclose()
