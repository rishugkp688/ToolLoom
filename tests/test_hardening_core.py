"""Hardening of the agent loop, sessions and checkpoints: damaged files, failed writes,
failing providers, deleted sessions and workspaces, and undo after an interrupted turn."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import time

import pytest

from toolloom.core import session as session_module
from toolloom.core.runtime import RewindError
from toolloom.core.session import SessionGone, SessionStore
from toolloom.llm.fake import FakeProvider, call
from toolloom.llm.types import Message, ProviderError, TextDelta, ToolCall
from toolloom.tools import hub as hub_module

from .conftest import collect

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

GOOD = {"type": "message", "id": "a1", "parent": None, "turn": True,
        "message": {"role": "user", "content": "hi"}}
COMMIT = "0" * 40


def _entry(**fields):
    return json.dumps({"type": "message", "id": "x", "parent": "a1", **fields})


# -- damaged transcripts and metadata ---------------------------------------------------


@pytest.mark.parametrize("line", [
    _entry(message="not a dict"),
    _entry(),  # no message
    _entry(message={"role": "assistant", "content": None}),
    _entry(message={"role": 5, "content": "x"}),
    _entry(message={"role": "assistant", "content": "", "tool_calls": [{"bogus": 1}]}),
    _entry(id=["x"], message={"role": "user", "content": "x"}),
    _entry(parent={"a": 1}, message={"role": "user", "content": "x"}),
    json.dumps({"type": "compaction", "id": "c", "parent": "a1"}),
    json.dumps({"type": "prune", "indices": ["x", None]}),
    json.dumps({"type": "prune", "ids": 5}),
    json.dumps({"type": "head", "to": ["x"]}),
    json.dumps({"type": "checkpoint", "turn": ["a1"], "commit": COMMIT}),
    json.dumps({"type": "checkpoint", "turn": "a1", "commit": "--output=x"}),
    json.dumps({"type": "restore", "id": "r", "target": COMMIT, "pre": COMMIT, "paths": 3}),
])
async def test_a_damaged_entry_is_skipped_and_the_session_still_runs(
        make_runtime, workspace, line):
    rt = make_runtime(["ok"])
    store = SessionStore(rt.config.sessions_dir)
    s = store.create(workspace)
    s.path.write_text(json.dumps(GOOD) + "\n" + line + "\n", encoding="utf-8")
    loaded = store.load(s.id)
    assert [m.content for m in loaded.messages] == ["hi"]
    assert loaded.checkpoints == []
    live = await rt.open(s.id)
    events = await collect(live.run("again"))
    assert events[-1]["stop_reason"] == "end_turn"
    assert [t["content"] for t in live.turns()] == ["hi", "again"]
    await rt.aclose()


@pytest.mark.parametrize("meta", [None, "[]", "{}", '{"workspace": 5}'])
def test_missing_or_damaged_metadata_reads_as_an_unknown_session(tmp_path, meta):
    # (Metadata that isn't JSON raises JSONDecodeError: test_review_core.py.)
    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    s.append(Message(role="user", content="hi"), turn=True)
    meta_path = s.path.with_suffix(".meta.json")
    if meta is None:
        meta_path.unlink()
    else:
        meta_path.write_text(meta, encoding="utf-8")
    with pytest.raises(KeyError):
        store.load(s.id)
    assert s.path.read_text(encoding="utf-8")  # the transcript is left alone
    assert all(isinstance(m, dict) for m in store.list())


def test_listing_tolerates_metadata_of_the_wrong_shape(tmp_path):
    store = SessionStore(tmp_path / "s")
    a, b = store.create(tmp_path), store.create(tmp_path)
    a.path.with_suffix(".meta.json").write_text("[1, 2]", encoding="utf-8")
    b.path.with_suffix(".meta.json").write_text(
        json.dumps({**b.meta, "updated": "yesterday"}), encoding="utf-8")
    assert [m["id"] for m in store.list()] == [b.id]


async def test_a_lone_surrogate_in_the_users_text_is_recorded(make_runtime, workspace):
    rt = make_runtime(["ok"])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("bad \ud800 text"))
    assert events[-1]["stop_reason"] == "end_turn"
    again = SessionStore(rt.config.sessions_dir).load(live.id)
    assert [m.content for m in again.messages] == ["bad \ud800 text", "ok"]
    await rt.aclose()


def test_a_failed_transcript_write_leaves_the_copy_as_the_file(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    s.append(Message(role="user", content="hi"), turn=True)

    def full(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session_module.Session, "_write", full)
    with pytest.raises(OSError):
        s.append(Message(role="assistant", content="lost"))
    assert [m.content for m in s.messages] == ["hi"] and len(s.ids) == 1
    monkeypatch.undo()
    s.append(Message(role="assistant", content="next"))
    assert [m.content for m in store.load(s.id).messages] == ["hi", "next"]


async def test_a_locked_metadata_file_does_not_break_a_turn(make_runtime, workspace,
                                                            monkeypatch):
    rt = make_runtime([call("python", "c1", code="1"), "done"])
    live = await rt.open(workspace=workspace)

    def locked(*_args):
        raise PermissionError(13, "being scanned")

    monkeypatch.setattr(session_module, "_write_atomic", locked)
    events = await collect(live.run("go"))
    assert events[-1]["stop_reason"] == "end_turn"
    assert [m.role for m in live.session.messages] == ["user", "assistant", "tool", "assistant"]
    await rt.aclose()


async def test_a_result_recorded_just_before_a_crash_is_not_doubled(make_runtime, workspace):
    two = Message(role="assistant", tool_calls=[ToolCall(id="c1", name="python",
                                                         arguments={"code": "1"}),
                                                ToolCall(id="c2", name="python",
                                                         arguments={"code": "2"})])
    rt = make_runtime([two, "unused"])
    live = await rt.open(workspace=workspace)
    real = live.session.update_meta
    armed = [True]

    def flaky(**changes):
        real(**changes)
        if armed[0] and live.session.messages[-1].role == "tool":
            armed[0] = False
            raise RuntimeError("meta bug")

    live.session.update_meta = flaky
    with pytest.raises(RuntimeError, match="meta bug"):
        await collect(live.run("go"))
    again = SessionStore(rt.config.sessions_dir).load(live.id)
    results = [m.tool_call_id for m in again.messages if m.role == "tool"]
    assert results == ["c1", "c2"]  # exactly one each
    await rt.aclose()


def test_a_claim_waits_out_a_lock_file_being_deleted(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    real, denied = os.open, [2]

    def pending_delete(path, *args, **kwargs):
        if str(path).endswith(".lock") and denied[0]:
            denied[0] -= 1
            raise PermissionError(13, "delete pending")  # (Windows, while deleting it)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(session_module.os, "open", pending_delete)
    lock = store.claim(s.id)
    assert lock is not None
    lock.release()
    denied[0] = 99  # it never goes away: the error is not mistaken for "busy"
    with pytest.raises(PermissionError):
        store.claim(s.id)


# -- failing providers ------------------------------------------------------------------


class _BreaksMidReply(FakeProvider):
    def __init__(self, exc: Exception):
        super().__init__()
        self.exc = exc

    async def stream(self, **kwargs):
        yield TextDelta("partial ")
        raise self.exc


@pytest.mark.parametrize("exc", [ProviderError("connection reset", retryable=True),
                                 RuntimeError("adapter bug")])
async def test_a_reply_cut_off_by_an_error_is_kept(make_runtime, workspace, exc):
    rt = make_runtime()
    rt.gateway.providers["fake"] = _BreaksMidReply(exc)
    live = await rt.open(workspace=workspace)
    if isinstance(exc, ProviderError):
        events = await collect(live.run("hi"))
        error = next(e for e in events if e["type"] == "error")
        assert "connection reset" in error["message"]
        assert events[-1] == {"type": "done", "stop_reason": "error"}
    else:  # a bug still surfaces as one (interfaces report it as internal)
        with pytest.raises(RuntimeError, match="adapter bug"):
            await collect(live.run("hi"))
    last = live.session.messages[-1]
    assert (last.role, last.content, last.stop_reason) == ("assistant", "partial ", "error")
    await rt.aclose()


async def test_each_context_overflow_in_a_long_turn_gets_a_retry(make_runtime, workspace):
    too_long = ProviderError("prompt is too long", status=400)
    rt = make_runtime(["a1"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("one " * 200))
    rt.fake.queue(too_long, "summary 1", call("python", "c1", code="1"),
                  too_long, "summary 2", "recovered")
    events = await collect(live.run("two " * 200))
    assert sum(e["type"] == "compaction" for e in events) == 2
    assert events[-1]["stop_reason"] == "end_turn"
    assert live.session.messages[-1].content == "recovered"
    await rt.aclose()


async def test_rewinding_a_compacted_session_to_its_start_leaves_only_the_note(
        make_runtime, workspace):
    rt = make_runtime(["a1", "a2"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("one " * 200))
    await collect(live.run("two " * 200))
    rt.fake.queue("the summary")
    assert await live.compact()
    assert live.session.compaction is not None
    first = live.turns()[0]["id"]
    result = await live.rewind(first)
    assert result["text"].startswith("one") and result["applied"]
    # The conversation is empty again apart from ToolLoom's note about the rewind (a
    # user message marked "note"); the compaction was on the set-aside branch.
    assert live.session.compaction is None and live.turns() == []
    assert len(live.session.messages) == 1 and live.session.describe(0)["note"]
    assert live.session.messages[0].content.startswith("[ToolLoom: the user rewound")
    await rt.aclose()


# -- MCP servers --------------------------------------------------------------------------


async def test_a_server_slow_to_start_doesnt_block_other_sessions(make_runtime, workspace,
                                                                  monkeypatch):
    real = hub_module.Connection.start

    async def start(self):
        if self.name == "slow":  # never answers; its start times out
            await asyncio.sleep(2)
            raise ConnectionError(f"MCP server {self.name!r}: no answer within 2 s")
        await real(self)

    monkeypatch.setattr(hub_module.Connection, "start", start)
    rt = make_runtime(["ok"])
    rt.config.mcp_servers["slow"] = {"command": "never-answers"}
    first = asyncio.create_task(rt.open(workspace=workspace))
    await asyncio.sleep(0.3)  # it is waiting for "slow" now
    await rt.remove_server("slow")
    started = time.monotonic()
    other = await rt.open(workspace=workspace)  # still uses calc, shared with the first
    assert time.monotonic() - started < 1.5
    assert not first.done()
    live = await first  # a server that failed to start doesn't fail the session
    assert live.hub.connections["slow"].error and live.hub.connections["calc"].session
    events = await collect(other.run("hi"))
    assert events[-1]["stop_reason"] == "end_turn"
    await rt.aclose()


# -- the system prompt ------------------------------------------------------------------


async def test_unreadable_skills_and_toolbox_modules_dont_stop_a_turn(make_runtime, workspace):
    (workspace / ".toolloom" / "skills" / "odd" / "SKILL.md").mkdir(parents=True)  # a folder
    tools = workspace / ".toolloom" / "tools"
    tools.mkdir(parents=True)
    (tools / "nul.py").write_bytes(b'"""doc"""\n\x00\n')
    rt = make_runtime(["ok"])
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("hi"))
    assert events[-1]["stop_reason"] == "end_turn"
    assert "import nul" in rt.fake.requests[0]["system"]
    await rt.aclose()


@pytest.mark.parametrize("raw", [b"\xef\xbb\xbf---\nname: a\ndescription: d\n---\n",
                                 b"---\r\nname: a\r\ndescription: d\r\n---\r\n"])
def test_skill_frontmatter_with_a_bom_or_crlf_is_read(tmp_path, raw):
    from toolloom.core.prompt import discover_skills

    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "SKILL.md").write_bytes(raw)
    [skill] = discover_skills([tmp_path])
    assert (skill.name, skill.description) == ("a", "d")


# -- sessions that go away --------------------------------------------------------------


async def test_a_session_deleted_by_another_process_is_not_brought_back(make_runtime,
                                                                       workspace):
    rt, other = make_runtime(["one"]), make_runtime()
    live = await rt.open(workspace=workspace)
    await collect(live.run("first"))
    await other.open(live.id)
    await other.delete_session(live.id)
    with pytest.raises(SessionGone, match="was deleted"):
        await collect(live.run("second"))
    with pytest.raises(KeyError):
        await live.compact()
    assert not live.session.path.exists()
    assert not live.session.path.with_suffix(".meta.json").exists()
    await rt.aclose()
    await other.aclose()


async def test_a_session_that_fails_to_open_is_not_left_behind(make_runtime, tmp_path):
    rt = make_runtime()
    not_a_folder = tmp_path / "file.txt"
    not_a_folder.write_text("x")
    with pytest.raises(OSError):
        await rt.open(workspace=not_a_folder)
    assert rt.store.list() == []
    await rt.aclose()


# -- checkpoints ------------------------------------------------------------------------


class _SlowAfterFirst(FakeProvider):
    """The second turn's reply never comes (the user stops it while it's 'thinking')."""

    async def stream(self, **kwargs):
        if kwargs["messages"][-1].content == "slow":
            await asyncio.sleep(60)
        async for event in super().stream(**kwargs):
            yield event


@needs_git
def test_git_never_inherits_our_stdin(tmp_path, monkeypatch):
    """Under a stdio MCP server stdin is the protocol pipe: git must not read it."""
    from toolloom.core import checkpoints as checkpoints_module

    real, seen = checkpoints_module.subprocess.run, []

    def run(*args, **kwargs):
        seen.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(checkpoints_module.subprocess, "run", run)
    (tmp_path / "ws").mkdir()
    (tmp_path / "ws" / "a.txt").write_text("x")
    cp = checkpoints_module.Checkpoints(tmp_path / "ws", tmp_path / "cp")
    assert cp.snapshot("s1") is not None
    assert seen and all(
        k.get("stdin") is subprocess.DEVNULL if "input" not in k else k["input"] is not None
        for k in seen)
    assert any("input" in k for k in seen)  # `git add` gets its paths on stdin


@needs_git
async def test_undo_still_works_after_a_turn_stopped_mid_reply(make_runtime, workspace):
    (workspace / "a.txt").write_text("0")
    rt = make_runtime(checkpoints=True)
    rt.gateway.providers["fake"] = _SlowAfterFirst(
        [call("write", "c1", path="a.txt", content="1"), "done"])
    live = await rt.open(workspace=workspace)
    await collect(live.run("one"))

    async def consume():
        async for _ in live.run("slow"):
            pass

    live.task = asyncio.create_task(consume())
    for _ in range(300):  # until its "before" snapshot is taken
        await asyncio.sleep(0.05)
        if live.agent._before is not None and live.agent._before.done():
            break
    live.task.cancel()
    await asyncio.gather(live.task, return_exceptions=True)
    slow = live.session.turns()[-1].id
    assert any(e.get("turn") == slow and e.get("phase") == "before"
               for e in live.session.checkpoints)
    result = await live.undo()
    assert result["applied"] and (workspace / "a.txt").read_text() == "0"
    await rt.aclose()


@needs_git
async def test_a_turn_without_a_checkpoint_doesnt_hide_older_ones(make_runtime, workspace):
    (workspace / "a.txt").write_text("0")
    rt = make_runtime([call("write", "c1", path="a.txt", content="1"), "done", "plain"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("one"))
    live.agent.checkpoints = None  # its snapshots fail or are skipped
    await collect(live.run("two"))
    live.agent.checkpoints = rt.checkpoints_for(workspace)
    result = await live.undo()
    assert result["applied"] and (workspace / "a.txt").read_text() == "0"
    await rt.aclose()


@needs_git
async def test_a_deleted_checkpoint_store_is_recreated(make_runtime, workspace):
    (workspace / "a.txt").write_text("0")
    rt = make_runtime([call("write", "c1", path="a.txt", content="1"), "done",
                       call("write", "c2", path="a.txt", content="2"), "done"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("one"))

    def writable(func, path, _exc):  # git's objects are read-only on Windows
        os.chmod(path, stat.S_IWRITE)
        func(path)

    shutil.rmtree(live.checkpoints.git_dir, onexc=writable)
    events = await collect(live.run("two"))
    assert any(e["type"] == "checkpoint" for e in events)
    result = await live.undo()
    assert result["applied"] and (workspace / "a.txt").read_text() == "1"
    await rt.aclose()


@needs_git
async def test_a_deleted_workspace_is_reported_as_such(make_runtime, tmp_path):
    ws = tmp_path / "my project ü"
    ws.mkdir()
    rt = make_runtime(["one", "two"], checkpoints=True)
    live = await rt.open(workspace=ws)
    await collect(live.run("first"))
    shutil.rmtree(ws)
    events = await collect(live.run("second"))
    notices = [e["text"] for e in events if e["type"] == "notice"]
    assert any("workspace folder no longer exists" in n for n in notices)
    assert live.checkpoints.disabled is None  # not mistaken for "git is not installed"
    with pytest.raises(RewindError, match="no longer exists"):
        await live.undo()
    await rt.aclose()


@pytest.mark.parametrize("content", [
    "{not json",
    "[1, 2]",
    '{"mcpServers": []}',
    '{"mcpServers": {"a": 5, "b": {"command": "x", "args": "notalist"}}}',
])
async def test_a_broken_project_config_never_stops_a_session(make_runtime, workspace, content):
    """A cloned repo's .toolloom/config.json must not stop the session (or, via
    SystemExit, end the web server); its servers are ignored with a warning."""
    (workspace / ".toolloom").mkdir()
    (workspace / ".toolloom" / "config.json").write_text(content, encoding="utf-8")
    rt = make_runtime(["hello"])
    live = await rt.open(workspace=workspace)
    events = [e async for e in live.run("hi")]
    assert events[-1]["type"] == "done"
    assert "a" not in live.hub.connections  # not an object: ignored
    if "b" in live.hub.connections:  # a wrong type: shown as a failed server, with why
        assert "args" in live.hub.connections["b"].error
    await rt.aclose()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_toolloom_home_inside_the_workspace_is_never_snapshot(tmp_path):
    """With TOOLLOOM_HOME inside the workspace, checkpoints must not record (or, on
    undo, rewrite) their own shadow repository or the session files."""
    from toolloom.core.checkpoints import Checkpoints

    ws = tmp_path / "ws"
    (ws / ".home" / "sessions").mkdir(parents=True)
    cp = Checkpoints(ws, ws / ".home" / "checkpoints")
    before = cp.snapshot("s")
    (ws / "a.txt").write_text("1")
    (ws / ".home" / "sessions" / "x.jsonl").write_text("{}")
    after = cp.snapshot("s")
    assert cp.changed(before, after) == {"a.txt"}


def test_the_subagent_change_scan_skips_toolloom_home(tmp_path):
    from toolloom.interfaces.mcp_agent import _snapshot

    (tmp_path / ".home" / "checkpoints").mkdir(parents=True)
    (tmp_path / ".home" / "checkpoints" / "HEAD").write_text("x")
    (tmp_path / "note.txt").write_text("ok")
    assert set(_snapshot(tmp_path, tmp_path / ".home")) == {"note.txt"}
