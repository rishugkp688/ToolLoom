"""Restores never destroy what they shouldn't: links, skipped files, folders in the way,
stale sessions, git settings (regressions found in review)."""

from __future__ import annotations

import os
import shutil
import sys
import time

import pytest

from toolloom.core.checkpoints import Checkpoints
from toolloom.core.runtime import RewindError
from toolloom.core.session import SessionStore
from toolloom.llm.fake import call
from toolloom.llm.types import Message

from .conftest import collect

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _link_dir(link, target) -> bool:
    """A junction on Windows (no special rights needed), a symlink elsewhere."""
    try:
        if sys.platform == "win32":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(target, link, target_is_directory=True)
    except OSError:
        return False
    return True


def _cp(tmp_path, **kw):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return ws, Checkpoints(ws, tmp_path / "cp", **kw)


def test_a_delete_never_follows_a_link(tmp_path):
    ws, cp = _cp(tmp_path)
    (ws / "src").mkdir()
    before = cp.snapshot("s")
    (ws / "gen").mkdir()
    (ws / "gen" / "out.txt").write_text("generated")
    after = cp.snapshot("s")
    # Later, gen/ becomes a link to src/, which holds a file of the same name.
    shutil.rmtree(ws / "gen")
    (ws / "src" / "out.txt").write_text("precious")
    if not _link_dir(ws / "gen", ws / "src"):
        pytest.skip("can't create a directory link here")
    changes, _ = cp.plan(before, cp.changed(before, after), after)
    failed = cp.apply(before, changes)
    assert (ws / "src" / "out.txt").read_text() == "precious"
    assert failed and "link" in failed[0]


def test_a_file_ignored_at_the_target_is_not_deleted(tmp_path):
    ws, cp = _cp(tmp_path)
    (ws / ".gitignore").write_text(".env\n")
    (ws / ".env").write_text("SECRET=1")
    time.sleep(4)  # well older than the snapshot (commit times have 1 s resolution)
    before = cp.snapshot("s")
    (ws / ".gitignore").write_text("")  # the turn stops ignoring it
    after = cp.snapshot("s")
    assert ".env" in cp.changed(before, after)
    changes, warnings = cp.plan(before, cp.changed(before, after), after)
    assert [c.path for c in changes] == [".gitignore"]
    assert any(".env" in w for w in warnings)
    cp.apply(before, changes)
    assert (ws / ".env").read_text() == "SECRET=1"


def test_a_file_too_big_at_the_target_is_left_alone(tmp_path):
    ws, cp = _cp(tmp_path, max_file_bytes=100)
    (ws / "data.bin").write_bytes(b"x" * 500)
    before = cp.snapshot("s")
    (ws / "data.bin").write_bytes(b"small")  # now under the limit: snapshotted
    after = cp.snapshot("s")
    changes, warnings = cp.plan(before, cp.changed(before, after), after)
    assert changes == [] and "wasn't snapshotted" in warnings[0]


def test_a_folder_in_the_way_is_not_wiped(tmp_path):
    ws, cp = _cp(tmp_path)
    (ws / "conf").write_text("file")
    before = cp.snapshot("s")
    (ws / "conf").unlink()
    (ws / "conf").mkdir()
    (ws / "conf" / "a.txt").write_text("agent")
    after = cp.snapshot("s")
    (ws / ".gitignore").write_text("*.local\n")
    (ws / "conf" / "secret.local").write_text("mine")
    changes, _ = cp.plan(before, cp.changed(before, after), after)
    failed = cp.apply(before, changes)
    assert (ws / "conf" / "secret.local").read_text() == "mine"
    assert not (ws / "conf" / "a.txt").exists()
    assert any("folder is in its place" in f for f in failed)


def test_workspace_gitattributes_and_stale_locks_dont_matter(tmp_path):
    ws, cp = _cp(tmp_path)
    (ws / ".gitattributes").write_text("* text eol=crlf\n")
    (ws / "a.txt").write_bytes(b"a\nb\n")
    before = cp.snapshot("s")
    (ws / "a.txt").write_bytes(b"changed\n")
    (cp.git_dir / "index.lock").write_text("")  # left by a killed git process
    after = cp.snapshot("s")
    assert after and cp.disabled is None
    changes, _ = cp.plan(before, {"a.txt"}, after)
    cp.apply(before, changes)
    assert (ws / "a.txt").read_bytes() == b"a\nb\n"  # exactly, no CRLF conversion


# -- through the runtime ---------------------------------------------------------------


async def test_undo_skips_turns_that_changed_no_files(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="a.txt", content="x"), "wrote", "just talk"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    await collect(live.run("a question"))  # changes nothing
    await live.undo()
    assert not (workspace / "a.txt").exists()
    await rt.aclose()


async def test_redo_rechecks_the_session_under_its_lock(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="a.txt", content="x"), "wrote"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    await live.undo()
    # Another process runs a turn in this session since: redo must not apply.
    other = SessionStore(rt.config.sessions_dir).load(live.id, repair=False)
    other.add_checkpoint({"type": "checkpoint", "turn": "t", "phase": "before",
                          "commit": other.checkpoints[0]["commit"]})
    with pytest.raises(RewindError, match="nothing to redo"):
        await live.redo()
    await rt.aclose()


async def test_apply_refuses_when_files_changed_since_the_preview(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="a.txt", content="x"), "wrote"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    preview = await live.undo(preview=True)
    (workspace / "b.txt").write_text("unrelated")  # doesn't change the plan
    await live.undo(expect=preview["changes"])
    assert not (workspace / "a.txt").exists()
    await live.redo()
    stale = await live.undo(preview=True)
    (workspace / "a.txt").unlink()  # the plan is different now
    with pytest.raises(RewindError, match="changed since the preview"):
        await live.undo(expect=stale["changes"])
    await rt.aclose()


def test_a_missing_parent_doesnt_make_a_session_unreadable(tmp_path):
    import json

    store = SessionStore(tmp_path / "s")
    s = store.create(tmp_path)
    s.append(Message(role="user", content="hi"), turn=True)
    with s.path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "message", "id": "x", "parent": "gone",
                             "message": {"role": "assistant", "content": "orphan"}}) + "\n")
    again = store.load(s.id)
    assert [m.content for m in again.messages] == ["orphan"]


# -- regressions from the second review ------------------------------------------------


def test_a_file_that_cant_be_snapshotted_now_is_never_overwritten(tmp_path):
    ws, cp = _cp(tmp_path, max_file_bytes=100)
    (ws / "f.txt").write_text("A")
    target = cp.snapshot("s")
    (ws / "f.txt").write_text("B")
    cp.snapshot("s")
    (ws / "f.txt").write_bytes(b"H" * 500)  # too big now: no stale "B" may stay indexed
    now = cp.snapshot("s")
    assert "f.txt" not in cp._files(now)
    changes, warnings = cp.plan(target, {"f.txt"}, now)
    assert changes == [] and "can't be snapshotted now" in warnings[0]
    cp.apply(target, changes)
    assert (ws / "f.txt").read_bytes() == b"H" * 500


def test_a_moved_file_is_deleted_on_restore(tmp_path):
    ws, cp = _cp(tmp_path)
    (ws / "old").mkdir()
    (ws / "old" / "a.py").write_text("code")
    time.sleep(2.5)  # older than the snapshot; a move keeps its times
    before = cp.snapshot("s")
    (ws / "new").mkdir()
    os.replace(ws / "old" / "a.py", ws / "new" / "a.py")
    after = cp.snapshot("s")
    changes, _ = cp.plan(before, cp.changed(before, after), after)
    assert {(c.path, c.action) for c in changes} == {("old/a.py", "create"),
                                                     ("new/a.py", "delete")}
    assert cp.apply(before, changes) == []
    assert (ws / "old" / "a.py").exists() and not (ws / "new").exists()


async def test_undo_goes_past_a_turn_whose_files_are_already_back(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="a.txt", content="x"), "wrote",
                       call("write", "c2", path="b.txt", content="y"), "wrote"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write a"))
    await collect(live.run("write b"))
    (workspace / "b.txt").unlink()  # the user put it back by hand
    first = await live.undo()
    assert first["changes"] == [] and [t["undone"] for t in live.turns()] == [False, True]
    await live.undo()
    assert not (workspace / "a.txt").exists()
    await rt.aclose()


async def test_a_failed_undo_leaves_the_turn_to_retry(make_runtime, workspace, monkeypatch):
    rt = make_runtime([call("write", "c1", path="a.txt", content="x"), "wrote"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)
    await collect(live.run("write it"))
    monkeypatch.setattr(live.checkpoints, "apply",
                        lambda target, changes: [f"{c.path}: locked" for c in changes])
    result = await live.undo()
    assert result["failed"] == ["a.txt: locked"]
    assert [t["undone"] for t in live.turns()] == [False]
    monkeypatch.undo()
    await live.undo()  # retries the same turn
    assert not (workspace / "a.txt").exists()
    assert [t["undone"] for t in live.turns()] == [True]
    await rt.aclose()


async def test_a_failing_concurrency_check_keeps_the_checkpoint(make_runtime, workspace):
    rt = make_runtime([call("write", "c1", path="a.txt", content="x"), "wrote"],
                      checkpoints=True)
    live = await rt.open(workspace=workspace)

    def broken():
        raise PermissionError("the lock file is being deleted")

    live.agent.concurrent = broken
    await collect(live.run("write it"))
    assert live.turns()[0]["checkpoint"]
    await live.undo()
    assert not (workspace / "a.txt").exists()
    await rt.aclose()
