"""Session tree, file checkpoints, undo/redo and rewind (fake provider, real kernel, real git)."""

from __future__ import annotations

import json
import shutil

import pytest

from toolloom.core.checkpoints import Checkpoints
from toolloom.core.runtime import RewindError
from toolloom.core.session import SessionStore
from toolloom.llm.fake import call
from toolloom.llm.types import Message

from .conftest import collect

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


# -- the session tree ------------------------------------------------------------------


def _msg(role: str, text: str) -> Message:
    return Message(role=role, content=text)


def test_rewind_sets_messages_aside_and_survives_reload(tmp_path):
    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    s.append(_msg("user", "one"), turn=True)
    s.append(_msg("assistant", "a1"))
    s.append(_msg("user", "two"), turn=True)
    s.append(_msg("assistant", "a2"))
    second = s.turns()[1]
    s.move_head(s.node_parent(second.id), "rewind")
    assert [m.content for m in s.messages] == ["one", "a1"]
    s.append(_msg("user", "two again"), turn=True)
    assert [m.content for m in s.messages] == ["one", "a1", "two again"]

    again = store.load(s.id)
    assert [m.content for m in again.messages] == ["one", "a1", "two again"]
    assert [t.message.content for t in again.turns()] == ["one", "two again"]
    # Nothing was deleted: the set-aside branch is still in the file.
    lines = [json.loads(x) for x in s.path.read_text(encoding="utf-8").splitlines()]
    assert sum(e["type"] == "message" for e in lines) == 5
    assert any(e["type"] == "head" for e in lines)


def test_compaction_and_pruning_follow_the_branch(tmp_path):
    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    for i in range(3):
        s.append(_msg("user", f"q{i}"), turn=True)
        s.append(Message(role="tool", tool_call_id=f"c{i}", name="python", content="x" * 500))
        s.append(_msg("assistant", f"a{i}"))
    third = s.turns()[2]
    s.add_pruned({1})  # the first tool output, on the shared part
    s.add_compaction("summary", third.index)
    assert s.compaction.first_kept == third.index

    s.move_head(s.node_parent(third.id), "rewind")  # back to before the compaction
    assert s.compaction is None and s.pruned == {1}
    s.append(_msg("user", "other"), turn=True)
    again = store.load(s.id)
    assert again.compaction is None and again.pruned == {1}
    assert again.messages[-1].content == "other"


def test_old_linear_files_still_load(tmp_path):
    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    entries = [
        {"type": "message", "message": {"role": "user", "content": "first"}},
        {"type": "message", "message": {"role": "assistant", "content": "a"}},
        {"type": "message", "message": {"role": "user", "content": "second"}},
        {"type": "message", "message": {"role": "tool", "tool_call_id": "c", "name": "python",
                                        "content": "out"}},
        {"type": "compaction", "summary": "sum", "first_kept": 2},
        {"type": "prune", "indices": [3]},
        {"type": "message", "message": {"role": "user", "content":
                                        "[Step limit reached: no more tool calls will run.]"}},
    ]
    s.path.write_text("".join(json.dumps(e) + "\n" for e in entries), encoding="utf-8")
    old = store.load(s.id, repair=False)
    assert [m.content for m in old.messages][:3] == ["first", "a", "second"]
    assert old.compaction.first_kept == 2 and old.pruned == {3}
    assert [t.message.content for t in old.turns()] == ["first", "second"]  # not our prompt
    # Continuing it in the new format, then rewinding to its first turn.
    old.append(_msg("user", "third"), turn=True)
    old.move_head(old.node_parent(old.turns()[0].id), "rewind")
    assert old.messages == []
    assert store.load(s.id).messages == []


# -- checkpoints -----------------------------------------------------------------------


@needs_git
def test_snapshots_respect_ignores_and_keep_exact_bytes(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".gitignore").write_text("secret/\n")
    (ws / "a.txt").write_bytes(b"one\r\n")
    (ws / "secret").mkdir()
    (ws / "secret" / "k").write_text("1")
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "m.js").write_text("1")
    cp = Checkpoints(ws, tmp_path / "cp", max_file_bytes=1000)
    before = cp.snapshot("s")
    (ws / "a.txt").write_bytes(b"two\r\n")
    (ws / "secret" / "k").write_text("2")
    (ws / "node_modules" / "m.js").write_text("2")
    (ws / "big.bin").write_bytes(b"x" * 5000)
    (ws / "new" / "deep").mkdir(parents=True)
    (ws / "new" / "deep" / "f.txt").write_text("new")
    after = cp.snapshot("s")
    assert cp.changed(before, after) == {"a.txt", "new/deep/f.txt"}
    changes, _ = cp.plan(before, cp.changed(before, after), after)
    assert {(c.path, c.action) for c in changes} == {("a.txt", "restore"),
                                                    ("new/deep/f.txt", "delete")}
    cp.apply(before, changes)
    assert (ws / "a.txt").read_bytes() == b"one\r\n"
    assert not (ws / "new").exists()  # emptied folders go too
    assert (ws / "secret" / "k").read_text() == "2"  # ignored: never touched
    assert (ws / "big.bin").exists()


@needs_git
def test_too_many_files_turns_checkpoints_off(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    for i in range(5):
        (ws / f"f{i}").write_text("x")
    cp = Checkpoints(ws, tmp_path / "cp", max_files=3)
    assert cp.snapshot("s") is None
    assert "more than 3 files" in cp.notice()
    assert cp.notice() is None  # said once


# -- undo, redo and rewind through the runtime -------------------------------------------


def _write_turn(name: str, content: str, cid: str):
    return [call("write", cid, path=name, content=content), f"wrote {name}"]


@needs_git
async def test_undo_puts_files_back_and_tells_the_model(make_runtime, workspace):
    (workspace / "app.py").write_text("v1\n")
    rt = make_runtime(
        _write_turn("app.py", "v2\n", "c1")
        # Changes made through Python count too, not just write/edit.
        + [call("python", "c2", code="open('made.txt', 'w').write('hi')"), "made it"],
        checkpoints=True,
    )
    live = await rt.open(workspace=workspace)
    events = await collect(live.run("change app"))
    checkpoint = next(e for e in events if e["type"] == "checkpoint")
    assert checkpoint["files"] == ["app.py"]
    await collect(live.run("make a file"))
    assert (workspace / "made.txt").exists()

    preview = await live.undo(preview=True)
    assert preview["changes"] == [{"path": "made.txt", "action": "delete"}]
    assert (workspace / "made.txt").exists() and not preview["applied"]

    await live.undo()
    assert not (workspace / "made.txt").exists()
    assert (workspace / "app.py").read_text() == "v2\n"  # only the last turn
    assert "undid the file changes" in live.session.messages[-1].content
    assert [t["undone"] for t in live.turns()] == [False, True]

    await live.undo()  # the turn before it
    assert (workspace / "app.py").read_text() == "v1\n"

    await live.redo()  # reverts the latest undo only
    assert (workspace / "app.py").read_text() == "v2\n"
    assert not (workspace / "made.txt").exists()
    with pytest.raises(RewindError, match="nothing to redo"):
        await live.redo()
    await rt.aclose()


@needs_git
async def test_rewind_conversation_and_files(make_runtime, workspace):
    rt = make_runtime(
        _write_turn("a.txt", "first\n", "c1") + _write_turn("a.txt", "second\n", "c2")
        + ["on the new branch"],
        checkpoints=True,
    )
    live = await rt.open(workspace=workspace)
    await collect(live.run("write first"))
    await collect(live.run("write second"))
    second = live.turns()[1]

    result = await live.rewind(second["id"])
    assert result["text"] == "write second"  # to edit and send again
    assert result["changes"] == [{"path": "a.txt", "action": "restore"}]
    assert (workspace / "a.txt").read_text() == "first\n"
    contents = [m.content for m in live.session.messages]
    assert "write second" not in contents
    assert "kernel kept running" in contents[-1]

    await collect(live.run("try again"))
    sid = live.id
    await rt.aclose()
    again = SessionStore(rt.config.sessions_dir).load(sid)
    assert [t.message.content for t in again.turns()] == ["write first", "try again"]
    # The model never saw the set-aside turn on the new branch.
    sent = " ".join(m.content for m in rt.fake.requests[-1]["messages"])
    assert "write second" not in sent and "kernel kept running" in sent


@needs_git
async def test_rewind_conversation_only_keeps_files_and_says_so(make_runtime, workspace):
    rt = make_runtime(_write_turn("a.txt", "x\n", "c1"), checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    await live.rewind(live.turns()[0]["id"], files=False)
    assert (workspace / "a.txt").read_text() == "x\n"
    assert "NOT put back" in live.session.messages[-1].content
    assert "a.txt" in live.session.messages[-1].content
    await rt.aclose()


@needs_git
async def test_drift_flags_files_edited_since_the_agent_changed_them(make_runtime, workspace):
    rt = make_runtime(_write_turn("a.txt", "agent\n", "c1"), checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    (workspace / "a.txt").write_text("my own edit\n")
    preview = await live.undo(preview=True)
    assert preview["drift"] == ["a.txt"]
    await rt.aclose()


@needs_git
async def test_interrupted_turn_without_after_snapshot_can_be_undone(make_runtime, workspace):
    rt = make_runtime(_write_turn("a.txt", "x\n", "c1"), checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    # As if the turn had been stopped: no "after" snapshot was recorded.
    live.session.checkpoints = [e for e in live.session.checkpoints if e.get("phase") != "after"]
    await live.undo()
    assert not (workspace / "a.txt").exists()
    await rt.aclose()


@needs_git
async def test_file_restores_wait_for_other_sessions_in_the_workspace(make_runtime, workspace):
    rt = make_runtime(_write_turn("a.txt", "x\n", "c1"), checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    other = rt.store.create(workspace)
    lock = rt.store.claim(other.id)  # another process is running a turn there
    try:
        with pytest.raises(RewindError, match="running a turn in this workspace"):
            await live.undo()
        await live.rewind(live.turns()[0]["id"], files=False)  # conversation only is fine
    finally:
        lock.release()
    await rt.aclose()


async def test_rewind_refuses_unknown_turns_and_works_without_checkpoints(
    make_runtime, workspace,
):
    rt = make_runtime(["hi"])  # checkpoints off
    live = await rt.open(workspace=workspace)
    await collect(live.run("hello"))
    with pytest.raises(RewindError, match="no such turn"):
        await live.rewind("nope")
    with pytest.raises(RewindError, match="checkpoints are off"):
        await live.undo()
    result = await live.rewind(live.turns()[0]["id"])  # conversation still rewinds
    assert result["warnings"] and live.session.turns() == []
    await rt.aclose()


@needs_git
async def test_deleting_a_session_drops_its_snapshots(make_runtime, workspace):
    rt = make_runtime(_write_turn("a.txt", "x\n", "c1"), checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    cp = live.checkpoints
    assert cp._ref(f"refs/toolloom/{live.id}")
    sid = live.id
    await rt.delete_session(sid)
    assert cp._ref(f"refs/toolloom/{sid}") is None
    await rt.aclose()


# -- the terminal ------------------------------------------------------------------------


@needs_git
async def test_cli_undo_and_rewind_preview_confirm_and_prefill(make_runtime, workspace, capsys):
    from toolloom.interfaces.cli import CLI

    answers: list[str] = []
    rt = make_runtime(_write_turn("a.txt", "one\n", "c1") + _write_turn("b.txt", "two\n", "c2"),
                      checkpoints=True)
    cli = CLI(rt, workspace=workspace, model=None, confirm=False,
              ask=lambda prompt: answers.pop(0))
    await cli.open()
    await cli.turn("make a")
    assert "1 file changed" in capsys.readouterr().out

    answers[:] = ["n"]  # declined: nothing happens
    await cli.command("/undo")
    assert "- a.txt" in capsys.readouterr().out and (workspace / "a.txt").exists()
    answers[:] = ["y"]
    await cli.command("/undo")
    assert not (workspace / "a.txt").exists()
    answers[:] = [""]  # Enter = yes
    await cli.command("/redo")
    assert (workspace / "a.txt").exists()

    await cli.turn("make b")
    answers[:] = ["b", "y"]  # both, confirmed
    await cli.command("/rewind 2")
    assert not (workspace / "b.txt").exists() and (workspace / "a.txt").exists()
    assert cli.prefill == "make b"
    await cli.command("/rewind 9")
    assert "pick a message from 1 to 1" in capsys.readouterr().out
    await rt.aclose()


# -- the web API ---------------------------------------------------------------------------


@needs_git
def test_web_undo_and_rewind(make_runtime, workspace):
    from fastapi.testclient import TestClient

    from toolloom.interfaces.web.server import create_app

    from .test_web import events_from

    rt = make_runtime(_write_turn("out.txt", "hi", "c1"), checkpoints=True)
    with TestClient(create_app(runtime=rt), base_url="http://localhost") as client:
        sid = client.post("/api/sessions", json={"workspace": str(workspace)}).json()["id"]
        client.post(f"/api/sessions/{sid}/messages", json={"text": "write"})
        events = events_from(client, sid)
        assert any(e["type"] == "checkpoint" and e["files"] == ["out.txt"] for e in events)

        preview = client.post(f"/api/sessions/{sid}/undo", json={"preview": True}).json()
        assert preview["changes"] == [{"path": "out.txt", "action": "delete"}]
        assert client.post(f"/api/sessions/{sid}/undo", json={}).json()["applied"]
        assert not (workspace / "out.txt").exists()
        assert client.post(f"/api/sessions/{sid}/undo", json={}).status_code == 422

        detail = client.get(f"/api/sessions/{sid}").json()
        first = detail["messages"][0]
        assert first["turn"] and not first["note"]
        assert detail["messages"][-1]["note"]  # the undo note, shown as a notice

        r = client.post(f"/api/sessions/{sid}/rewind",
                        json={"turn": first["id"], "files": False}).json()
        assert r["text"] == "write"
        assert client.get(f"/api/sessions/{sid}/turns").json() == []
        assert client.post(f"/api/sessions/{sid}/rewind", json={"turn": "x"}).status_code == 422
