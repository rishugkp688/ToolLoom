"""Regression tests for reviewed core/tools bugs: session locking and repair, spill
failures, steering at the end of a turn, and kernel interrupts and kills."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
from contextlib import aclosing
from pathlib import Path

import pytest

from toolloom.core.context import ContextConfig, ContextManager
from toolloom.core.session import SessionBusy, SessionStore, _try_lock, _unlock
from toolloom.llm.fake import call
from toolloom.llm.types import Message, ProviderError, ToolCall
from toolloom.tools import kernel as kernel_module
from toolloom.tools.kernel import Kernel

from .conftest import WINDOWS, collect, gone, pid_alive, read_pid, sleep_cmd

# --- sessions: repair under the lock ---------------------------------------------------


def _crash_mid_call(rt, sid: str) -> None:
    """Another process claims the session, records a tool call and dies before its
    result (the OS drops its lock)."""
    other = SessionStore(rt.config.sessions_dir)
    lock = other.claim(sid)
    assert lock is not None
    copy = other.load(sid, repair=False)
    copy.append(Message(role="assistant", tool_calls=[ToolCall(id="d1", name="python")]))
    lock.release()


async def test_a_turn_closes_a_tool_call_a_crashed_process_left_open(make_runtime, workspace):
    rt = make_runtime(["first", "second"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("hello"))
    _crash_mid_call(rt, live.id)
    await collect(live.run("again"))
    roles = [(m.role, m.tool_call_id, m.content) for m in live.session.messages]
    assert roles[2:5] == [
        ("assistant", None, ""),
        ("tool", "d1", "[interrupted: no result was recorded]"),
        ("user", None, "again"),
    ]
    sent = rt.fake.requests[1]["messages"]
    assert [m.role for m in sent[-3:]] == ["assistant", "tool", "user"]
    on_disk = SessionStore(rt.config.sessions_dir).load(live.id, repair=False)
    assert [m.tool_call_id for m in on_disk.messages if m.role == "tool"] == ["d1"]
    await rt.aclose()


async def test_opening_a_session_never_repairs_it_without_the_lock(make_runtime, workspace):
    rt = make_runtime(["first"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("hello"))
    sid = live.id
    await rt.close_session(sid)
    other = SessionStore(rt.config.sessions_dir)
    lock = other.claim(sid)  # still running elsewhere, mid tool call
    copy = other.load(sid, repair=False)
    copy.append(Message(role="assistant", tool_calls=[ToolCall(id="d1", name="python")]))
    size = copy.path.stat().st_size
    try:
        reopened = await rt.open(sid)
        assert copy.path.stat().st_size == size  # nothing written
        assert reopened.session.messages[-1].tool_calls[0].id == "d1"
        assert SessionStore(rt.config.sessions_dir).load(sid).messages[-1].role == "assistant"
        assert copy.path.stat().st_size == size  # load(repair=True) doesn't steal it either
    finally:
        lock.release()
    rt.fake.queue("ok")
    await collect(reopened.run("go on"))
    assert [m.role for m in reopened.session.messages[-4:]] == [
        "assistant", "tool", "user", "assistant"]
    await rt.aclose()


# --- sessions: locks, meta, delete ----------------------------------------------------


def test_a_claim_waits_out_a_brief_probe(tmp_path):
    store = SessionStore(tmp_path)
    fd = os.open(tmp_path / "s1.lock", os.O_RDWR | os.O_CREAT)
    try:
        assert _try_lock(fd)  # another process's busy() probe, for a moment
        timer = threading.Timer(0.05, _unlock, args=(fd,))
        timer.start()
        lock = store.claim("s1")
        timer.join()
        assert lock is not None
        lock.release()
    finally:
        os.close(fd)


@pytest.mark.skipif(WINDOWS, reason="msvcrt has no shared locks")
def test_probes_take_a_shared_lock(tmp_path):
    store = SessionStore(tmp_path)
    fd = os.open(tmp_path / "s1.lock", os.O_RDWR | os.O_CREAT)
    try:
        assert _try_lock(fd, shared=True)  # a concurrent probe
        assert not store.busy("s1")  # probes don't see each other as a running turn
        assert store.claim("s1", wait=False) is None
    finally:
        _unlock(fd)
        os.close(fd)


def test_meta_writes_are_atomic_and_reads_tolerate_a_torn_file(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    session = store.create(tmp_path)
    meta_path = session.path.with_suffix(".meta.json")
    with open(meta_path, encoding="utf-8"):  # a reader has it open (Windows: replace waits)
        session.update_meta(title="kept")
    assert json.loads(meta_path.read_text())["title"] == "kept"
    assert not list(meta_path.parent.glob("*.tmp"))
    meta_path.write_text('{"title": "half', encoding="utf-8")
    store.reload(session)  # keeps the meta it had
    assert session.meta["title"] == "kept"
    with pytest.raises(json.JSONDecodeError):
        store.load(session.id)  # no earlier copy to fall back on


async def test_a_session_running_elsewhere_cannot_be_deleted(make_runtime, workspace):
    rt = make_runtime(["hi"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("hello"))
    sid = live.id
    lock = SessionStore(rt.config.sessions_dir).claim(sid)
    try:
        with pytest.raises(SessionBusy):
            await rt.delete_session(sid)
        with pytest.raises(SessionBusy):
            rt.store.delete(sid)
        assert live.session.path.exists() and sid in rt.live  # untouched
    finally:
        lock.release()
    await rt.delete_session(sid)
    assert not live.session.path.exists() and sid not in rt.live
    await rt.aclose()


# --- spill ---------------------------------------------------------------------------


def test_spill_truncates_inline_when_the_output_cannot_be_saved(tmp_path):
    store = SessionStore(tmp_path / "sessions")
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".toolloom").write_text("a file where the folder should be")
    session = store.create(ws)
    ctx = ContextManager(session, None, ContextConfig(max_tool_output_chars=100))
    text = "H" * 200 + "T" * 200
    out = ctx.spill(text, "c1")
    assert out.startswith("H" * 60) and out.endswith("T" * 30)
    assert "could not be saved" in out and len(out) < len(text)


async def test_a_tool_whose_output_cannot_be_spilled_still_records_its_result(
    make_runtime, workspace, monkeypatch
):
    rt = make_runtime([call("python", "c1", code="print('x' * 500)"), "done"])
    rt.config.context.max_tool_output_chars = 100
    live = await rt.open(workspace=workspace)
    real = Path.write_text

    def write_text(self, *args, **kwargs):
        if self.parent.name == "outputs":
            raise OSError(28, "No space left on device")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    events = await collect(live.run("go"))
    monkeypatch.undo()
    result = next(e for e in events if e["type"] == "tool_result")
    assert not result["is_error"] and "could not be saved" in result["content"]
    assert "not run" not in result["content"]
    await rt.aclose()


# --- steering ------------------------------------------------------------------------


async def test_steer_is_refused_when_no_turn_can_deliver_it(make_runtime, workspace,
                                                           monkeypatch):
    from toolloom.core import titles

    async def slow_title(*_args):
        await asyncio.sleep(0.4)
        return "A title"

    monkeypatch.setattr(titles, "generate_title", slow_title)
    rt = make_runtime(["answer", "next answer"], titles=True)
    live = await rt.open(workspace=workspace)
    assert live.agent.steer("nobody is running") is False
    events: list[dict] = []

    async def consume():
        async for event in live.run("start"):
            events.append(event)

    task = asyncio.create_task(consume())
    while not any(e["type"] == "assistant" for e in events):
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)  # the turn is waiting for its title now
    assert not any(e["type"] == "done" for e in events)
    assert live.agent.steer("too late") is False
    await task
    assert [e["type"] for e in events[-2:]] == ["title", "done"]
    events.clear()
    await collect(live.run("next"))
    users = [m.content for m in live.session.messages if m.role == "user"]
    assert users == ["start", "next"]  # nothing stranded
    await rt.aclose()


async def test_steering_accepted_before_a_provider_error_is_recorded(make_runtime, workspace):
    rt = make_runtime()
    live = await rt.open(workspace=workspace)

    def fail(_messages, _tools):
        assert live.agent.steer("mid-stream") is True
        return ProviderError("boom", status=400)

    rt.fake.queue(fail)
    events = await collect(live.run("start"))
    kinds = [(e["type"], e.get("content")) for e in events]
    assert kinds[:2] == [("user", "start"), ("user", "mid-stream")]
    assert [e["type"] for e in events[-2:]] == ["error", "done"]
    assert live.agent.steer("after") is False
    users = [m.content for m in live.session.messages if m.role == "user"]
    assert users == ["start", "mid-stream"]
    await rt.aclose()


async def test_steering_left_by_a_stopped_turn_goes_before_the_next_message(
    make_runtime, workspace
):
    rt = make_runtime([call("python", "c1", code="1"), "answer"])
    live = await rt.open(workspace=workspace)
    async with aclosing(live.run("start")) as events:
        async for event in events:
            if event["type"] == "tool_start":
                assert live.agent.steer("steered") is True
                break  # the user stops the turn before the next step
    events = await collect(live.run("next"))
    users = [(e["content"], e.get("steered", False)) for e in events if e["type"] == "user"]
    assert users == [("steered", True), ("next", False)]
    tail = [(m.role, m.content) for m in live.session.messages[-4:]]
    assert tail == [("tool", "[interrupted by the user]"), ("user", "steered"),
                    ("user", "next"), ("assistant", "answer")]
    await rt.aclose()


# --- kernel ---------------------------------------------------------------------------


def _signal_kernel(k: Kernel) -> None:
    if os.name == "posix":
        os.kill(k._proc.pid, signal.SIGINT)
    else:
        os.kill(k._proc.pid, signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]


async def test_an_interrupt_between_cells_is_ignored(workspace):
    k = Kernel(workspace)
    try:
        await k.execute("keep = 41")
        pid = k._proc.pid
        _signal_kernel(k)  # a stop that arrived after the cell had finished
        await asyncio.sleep(0.5)
        assert k.alive and k._proc.pid == pid
        assert await k.execute("keep + 1") == ("42\n", False)
    finally:
        await k.close()


async def test_interrupting_a_code_mode_call_keeps_the_kernel(workspace):
    started = asyncio.Event()

    async def slow_tool(server, tool, args):
        started.set()
        await asyncio.sleep(30)
        return True, "never"

    index = {"srv": {"wait": ["srv", "wait", {}, []]}}
    k = Kernel(workspace, call_tool=slow_tool, tool_index=lambda: index)
    try:
        await k.execute("keep = 41")
        pid = k._proc.pid
        task = asyncio.create_task(k.execute("mcp.srv.wait()"))
        await asyncio.wait_for(started.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert k.alive and k._proc.pid == pid  # interrupted, not killed
        assert await k.execute("keep + 1") == ("42\n", False)
    finally:
        await k.close()


async def test_finished_bg_jobs_leave_no_kill_markers(workspace):
    k = Kernel(workspace)
    try:
        await k.execute(f"j = bg({sleep_cmd(30)!r}, name='long')")
        markers = list(k._tmp.glob("*.pgid"))
        assert len(markers) == (0 if WINDOWS else 1)  # Windows: taskkill /T covers it
        await k.execute(f"q = bg({sleep_cmd(0)!r}, name='quick')\nq.proc.wait()")
        await k.execute("1")  # the next cell drops markers of finished jobs
        assert list(k._tmp.glob("*.pgid")) == markers
        await k.execute("j.stop()")
        assert list(k._tmp.glob("*.pgid")) == []
    finally:
        await k.close()


async def test_a_kernel_that_fails_to_start_is_killed(workspace, tmp_path, monkeypatch):
    pidfile = tmp_path / "child.pid"
    fake = tmp_path / "bad_child.py"
    fake.write_text(
        "import os, sys, time\n"
        f"open({str(pidfile)!r}, 'w').write(str(os.getpid()))\n"
        "print('{\"op\": \"nope\"}', flush=True)\n"
        "time.sleep(60)\n"
    )
    monkeypatch.setattr(kernel_module, "CHILD", fake)
    k = Kernel(workspace, python=sys.executable)
    try:
        with pytest.raises(RuntimeError, match="failed to start"):
            await k.start()
        assert k._proc is None and not k.alive
        child = await read_pid(pidfile)
        assert await gone(child)
        assert not pid_alive(child)
    finally:
        await k.close()
