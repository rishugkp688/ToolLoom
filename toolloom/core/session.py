"""Append-only JSONL sessions. The file is the complete, human-readable transcript.

A session is a tree. Messages and compactions are nodes with an ``id`` and the
``parent`` they continue; ``head`` is the newest node of the active branch, and
``Session.messages`` is that branch from its first message to the head. Rewinding
appends a ``head`` entry that moves it back. Nothing is ever deleted or rewritten.

Entry types:
  {"type": "message", "id", "parent", "message": {...}, "turn"?: true, "note"?: true}
  {"type": "compaction", "id", "parent", "summary": str, "keep": message id | None}
  {"type": "prune", "ids": [message id, ...]}          # tool outputs hidden from the model
  {"type": "head", "to": node id | None, "reason": "rewind"}
  {"type": "checkpoint", "turn": message id, "phase": "before" | "after", "commit": str}
  {"type": "restore", "id", "target": str, "pre": str, "paths": [...], "turns": [...],
   "redo"?: restore id}                                # files put back (core/checkpoints.py)
Older files have no ids: their entries form one branch, compaction's ``first_kept`` and
prune's ``indices`` are positions in it, and they get ids "L0", "L1"… when read.
A sidecar ``<id>.meta.json`` holds title/workspace/model for fast listing.

Several processes can open the same session (the web UI, a subagent server started by
Codex or Claude Code). Only one may write it at a time: the process running a turn holds
an exclusive lock on ``<id>.lock`` (released by the OS if it dies). The others read it
without repairing it, and reload a copy the file has grown past. Only the process
holding the lock repairs a transcript.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..llm.types import Message

try:
    import fcntl
except ImportError:  # Windows: msvcrt byte-range locks instead of flock
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]


def _try_lock(fd: int, *, shared: bool = False) -> bool:
    """Take a non-blocking lock on fd's file (False if someone holds it). Exclusive,
    unless ``shared`` (POSIX only: msvcrt has no shared locks). Like flock, a second
    descriptor conflicts even within the same process."""
    try:
        if fcntl is not None:
            fcntl.flock(fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        elif msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # byte 0; locking past EOF is allowed
    except OSError:
        return False
    return True


def _unlock(fd: int) -> None:
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass


_CAN_LOCK = fcntl is not None or msvcrt is not None
# A probe (busy(), or a claim by another process) holds the lock for a moment; a claim
# retries this many times, this many seconds apart, before it reports the session busy.
_RETRIES, _RETRY_DELAY = 10, 0.02


def _write_atomic(path: Path, text: str) -> None:
    """Replace path's content in one step, so a reader never sees half of it."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        for _ in range(_RETRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:  # Windows: a reader has the file open right now
                time.sleep(_RETRY_DELAY)
        path.write_text(text, encoding="utf-8")  # last resort: a plain write
    finally:
        tmp.unlink(missing_ok=True)


class SessionBusy(RuntimeError):
    """The session is running a turn in another process."""

    def __init__(self, sid: str) -> None:
        super().__init__(
            f"session {sid} is running in another ToolLoom process (the web UI or a "
            "subagent server); wait for it to finish"
        )


class SessionGone(KeyError):
    """The session was deleted (by another process) after this copy was opened."""

    def __init__(self, sid: str) -> None:
        super().__init__(sid)
        self.sid = sid

    def __str__(self) -> str:
        return f"session {self.sid} was deleted; start a new session"


class SessionLock:
    """An exclusive claim on a session for the duration of a turn."""

    def __init__(self, fd: int | None) -> None:
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            _unlock(self._fd)  # Windows doesn't promise to drop it at close right away
            os.close(self._fd)
            self._fd = None

    __del__ = release  # a lock nobody holds any more must not block the session


@dataclass
class Compaction:
    summary: str
    first_kept: int  # position in the active branch


@dataclass
class _Node:
    parent: str | None
    message: Message | None = None  # None: a compaction
    summary: str = ""
    keep: str | None = None  # a compaction's first kept message (None: everything before it)
    turn: bool = False  # a user message that started a turn (where a rewind can go)
    note: bool = False  # a note ToolLoom wrote for the model (after an undo or a rewind)


@dataclass
class Turn:
    """A user message that started a turn on the active branch."""

    index: int  # position in Session.messages
    id: str
    message: Message


# Prompts the agent writes as user messages (agent.py); they never start a turn.
_NOT_TURNS = ("[Your previous reply hit the output token limit", "[Step limit reached")


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class Session:
    id: str
    path: Path
    meta: dict[str, Any]
    messages: list[Message] = field(default_factory=list)  # the active branch
    compaction: Compaction | None = None
    pruned: set[int] = field(default_factory=set)  # positions in the active branch
    size: int = 0  # bytes of the transcript this copy has seen (its own writes included)
    ids: list[str] = field(default_factory=list)  # node id of each message in `messages`
    head: str | None = None
    # Checkpoint and restore entries, in file order (see core/checkpoints.py).
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    _nodes: dict[str, _Node] = field(default_factory=dict, repr=False)
    _pruned_ids: set[str] = field(default_factory=set, repr=False)

    @property
    def workspace(self) -> Path:
        return Path(self.meta["workspace"])

    def _write(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False, default=str)
        try:
            line.encode("utf-8")
        except UnicodeEncodeError:  # a lone surrogate (from a client or a tool): escape it
            line = json.dumps(entry, default=str)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            self.size = fh.tell()

    def stale(self) -> bool:
        """True when another process appended to the transcript since this copy read it."""
        try:
            return self.path.stat().st_size != self.size
        except OSError:
            return False

    def append(self, message: Message, *, turn: bool = False, note: bool = False) -> int:
        """Add a message at the head. ``turn``: a user message starting a turn."""
        nid = _new_id()
        entry: dict[str, Any] = {
            "type": "message", "id": nid, "parent": self.head, "ts": time.time(),
            "message": message.to_dict(),
        }
        if turn:
            entry["turn"] = True
        if note:
            entry["note"] = True
        self._write(entry)  # first: if it fails, this copy still matches the file
        self._nodes[nid] = _Node(self.head, message, turn=turn, note=note)
        self.head = nid
        self.messages.append(message)
        self.ids.append(nid)
        if message.role == "user" and not self.meta.get("title"):
            self.update_meta(title=_title(message.content))
        else:
            self.update_meta()
        return len(self.messages) - 1

    def add_compaction(self, summary: str, first_kept: int) -> None:
        keep = self.ids[first_kept] if first_kept < len(self.ids) else None
        nid = _new_id()
        self._write({"type": "compaction", "id": nid, "parent": self.head, "ts": time.time(),
                     "summary": summary, "keep": keep})
        self._nodes[nid] = _Node(self.head, summary=summary, keep=keep)
        self.head = nid
        self.compaction = Compaction(summary, first_kept)

    def add_pruned(self, indices: set[int]) -> None:
        new = indices - self.pruned
        if new:
            ids = sorted(self.ids[i] for i in new)
            self._write({"type": "prune", "ts": time.time(), "ids": ids})
            self.pruned |= new
            self._pruned_ids.update(ids)

    # -- the tree ----------------------------------------------------------------------

    def turns(self) -> list[Turn]:
        """The turns of the active branch, oldest first."""
        return [
            Turn(i, nid, m) for i, (nid, m) in enumerate(zip(self.ids, self.messages, strict=True))
            if self._nodes[nid].turn
        ]

    def describe(self, index: int) -> dict[str, Any]:
        """The node id of ``messages[index]`` and whether it started a turn or is a
        note ToolLoom wrote (interfaces show notes differently)."""
        nid = self.ids[index]
        node = self._nodes[nid]
        return {"id": nid, "turn": node.turn, "note": node.note}

    def node_parent(self, nid: str) -> str | None:
        return self._nodes[nid].parent

    def move_head(self, to: str | None, reason: str) -> None:
        """Make ``to`` (a node id, or None for an empty conversation) the head. The
        messages after it stay in the file, on a branch that is no longer active."""
        if to is not None and to not in self._nodes:
            raise KeyError(to)
        self._write({"type": "head", "ts": time.time(), "to": to, "from": self.head,
                     "reason": reason})
        self.head = to
        self._rebuild()
        self.update_meta()

    def add_checkpoint(self, entry: dict[str, Any]) -> None:
        """Record a checkpoint or restore entry (see core/checkpoints.py)."""
        entry = {**entry, "ts": time.time()}
        self._write(entry)
        self.checkpoints.append(entry)

    def _rebuild(self) -> None:
        """Derive messages, compaction and pruned for the active branch."""
        path: list[tuple[str, _Node]] = []
        nid, seen = self.head, set()
        # An unknown parent (a damaged line) or a cycle ends the branch there instead of
        # making the whole session unreadable.
        while nid is not None and nid in self._nodes and nid not in seen:
            seen.add(nid)
            node = self._nodes[nid]
            path.append((nid, node))
            nid = node.parent
        path.reverse()
        self.messages, self.ids, self.compaction = [], [], None
        for nid, node in path:
            if node.message is not None:
                self.messages.append(node.message)
                self.ids.append(nid)
            else:  # the newest compaction on the branch applies
                kept = len(self.ids)
                if node.keep is not None and node.keep in self.ids:
                    kept = self.ids.index(node.keep)
                self.compaction = Compaction(node.summary, kept)
        self.pruned = {i for i, nid in enumerate(self.ids) if nid in self._pruned_ids}

    def _load(self, entry: dict[str, Any], legacy: list[int]) -> None:
        """Apply one transcript entry while reading. ``legacy`` counts the old-format
        nodes seen so far (they get the ids "L0", "L1"…)."""
        kind = entry.get("type")
        if kind in ("message", "compaction"):
            nid = entry.get("id")
            if nid is None:  # an old linear file: the node continues the head
                nid, parent = f"L{legacy[0]}", self.head
                legacy[0] += 1
            else:
                parent = entry.get("parent")
            if not isinstance(nid, str) or not isinstance(parent, (str, type(None))):
                raise TypeError("node ids must be strings")
            if kind == "message":
                message = Message.from_dict(entry["message"])
                if (message.role not in ("user", "assistant", "tool")
                        or not isinstance(message.content, str)):
                    raise TypeError("not a message")
                if "id" in entry:
                    turn = bool(entry.get("turn"))
                else:  # older files didn't mark turns: any user message but our own
                    turn = message.role == "user" and not message.content.startswith(_NOT_TURNS)
                self._nodes[nid] = _Node(parent, message, turn=turn, note=bool(entry.get("note")))
            else:
                keep = entry.get("keep")
                if "id" not in entry:  # first_kept is a position on the (linear) branch
                    self._rebuild()
                    first = int(entry.get("first_kept", 0))
                    keep = self.ids[first] if first < len(self.ids) else None
                if not isinstance(entry["summary"], str):
                    raise TypeError("not a summary")
                self._nodes[nid] = _Node(parent, summary=entry["summary"], keep=keep)
            self.head = nid
        elif kind == "prune":
            if "ids" in entry:
                self._pruned_ids.update(i for i in entry["ids"] if isinstance(i, str))
            else:
                self._rebuild()
                self._pruned_ids.update(
                    self.ids[i] for i in entry.get("indices", [])
                    if isinstance(i, int) and 0 <= i < len(self.ids)
                )
        elif kind == "head":
            to = entry.get("to")
            if to is None or (isinstance(to, str) and to in self._nodes):
                self.head = to
        elif kind in ("checkpoint", "restore") and _valid_checkpoint(entry):
            self.checkpoints.append(entry)

    def update_meta(self, **changes: Any) -> None:
        self.meta.update(changes)
        self.meta["updated"] = time.time()
        self.meta["message_count"] = len(self.messages)
        try:
            _write_atomic(self.path.with_suffix(".meta.json"), json.dumps(self.meta, indent=2))
        except OSError:  # locked by a scanner or a sync client: the next update writes it
            pass


_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _valid_checkpoint(entry: dict[str, Any]) -> bool:
    """A checkpoint or restore entry whose fields have the types the code relies on.
    Commits must be git object ids: they are passed to git as arguments."""
    def commit(value: Any, optional: bool = False) -> bool:
        return (optional and value is None) or (
            isinstance(value, str) and _COMMIT.fullmatch(value) is not None)

    def strings(value: Any) -> bool:
        return isinstance(value, list) and all(isinstance(v, str) for v in value)

    if entry["type"] == "checkpoint":
        return isinstance(entry.get("turn"), str) and commit(entry.get("commit"))
    return (isinstance(entry.get("id"), str) and commit(entry.get("target"))
            and commit(entry.get("pre")) and commit(entry.get("post"), True)
            and strings(entry.get("paths", [])) and strings(entry.get("turns", []))
            and isinstance(entry.get("redo"), (str, type(None))))


def _title(text: str) -> str:
    line = " ".join(text.split())
    return line[:80] + ("…" if len(line) > 80 else "") or "New session"


class SessionStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def create(self, workspace: Path, model: str | None = None) -> Session:
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        now = time.time()
        meta = {
            "id": sid,
            "title": "",
            "workspace": str(Path(workspace).resolve()),
            "model": model,
            "created": now,
            "updated": now,
            "message_count": 0,
        }
        session = Session(id=sid, path=self.root / f"{sid}.jsonl", meta=meta)
        session.path.touch()
        session.update_meta()
        return session

    def load(self, sid: str, *, repair: bool = True) -> Session:
        """Load a session to continue it. ``repair=False`` only reads it: the session
        may still be running in another process, so nothing is written. With
        ``repair`` it is repaired only if no process is running it (under its lock)."""
        if Path(sid).name != sid:
            raise KeyError(sid)
        path = self.root / f"{sid}.jsonl"
        if not path.exists():
            raise KeyError(sid)
        session = Session(id=sid, path=path, meta={})
        self._read(session)
        if repair:
            lock = self.claim(sid, wait=False)
            if lock is not None:
                try:
                    self.repair(session)
                finally:
                    lock.release()
        return session

    def reload(self, session: Session) -> None:
        """Re-read a session in place (another process changed it). Nothing is written."""
        self._read(session)

    def repair(self, session: Session) -> None:
        """Bring ``session`` up to date and close what a crashed writer left open (a
        torn last line, tool calls without results). Call it only while holding the
        session's lock (see ``claim``): it writes the transcript. Raises SessionGone if
        the session was deleted: appending would bring back half a transcript."""
        if not session.path.exists():
            raise SessionGone(session.id)
        if session.stale():
            self._read(session)
        with session.path.open("rb") as fh:
            end = fh.seek(0, os.SEEK_END)
            torn = False
            if end:
                fh.seek(end - 1)
                torn = fh.read(1) != b"\n"
        # A crash may omit the last newline, even after a complete JSON object.
        # Keep the original bytes and give the next record its own line.
        if torn:
            with session.path.open("ab") as fh:
                fh.write(b"\n")
                session.size = fh.tell()
        _repair(session)

    def _read_meta(self, session: Session) -> dict[str, Any]:
        path = session.path.with_suffix(".meta.json")
        error: Exception = KeyError(session.id)
        for attempt in range(_RETRIES):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and isinstance(meta.get("workspace"), str):
                    return meta
            except (json.JSONDecodeError, UnicodeDecodeError, PermissionError) as exc:
                error = exc  # half written (by an older version), or being replaced (Windows)
            except OSError:
                break  # gone: retrying won't bring it back
            if attempt < _RETRIES - 1:
                time.sleep(_RETRY_DELAY)
        if session.meta:
            return session.meta  # keep the copy we have
        # Without its metadata a session has no workspace to run in. Missing, or not a
        # session's metadata: report it as unknown (the transcript stays untouched).
        raise error

    def _read(self, session: Session) -> None:
        path = session.path
        session.meta = self._read_meta(session)
        session.head = None
        session._nodes, session._pruned_ids, session.checkpoints = {}, set(), []
        legacy = [0]
        with path.open("rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue  # tolerate a torn final line
                if isinstance(entry, dict):
                    try:
                        session._load(entry, legacy)
                    except (KeyError, TypeError, ValueError, AttributeError):
                        continue  # a damaged entry is skipped, not the whole session
            session.size = fh.tell()
        session._rebuild()

    def _lock_path(self, sid: str) -> Path:
        if not sid or Path(sid).name != sid:  # "..\x" must never reach a path join
            raise KeyError(sid)
        return self.root / f"{sid}.lock"

    def claim(self, sid: str, *, wait: bool = True) -> SessionLock | None:
        """Lock the session for a turn, or None if another process is running it.
        Another process's busy() probe can hold the lock for a moment, so it retries
        briefly (``wait=False``: a single attempt)."""
        if not _CAN_LOCK:
            return SessionLock(None)
        fd, denied = None, None
        for attempt in range(_RETRIES if wait else 1):
            if attempt:
                time.sleep(_RETRY_DELAY)
            if fd is None:
                try:
                    fd = os.open(self._lock_path(sid), os.O_RDWR | os.O_CREAT, 0o644)
                except PermissionError as exc:  # Windows: another process is deleting it
                    denied = exc
                    continue
            if _try_lock(fd):
                return SessionLock(fd)
        if fd is None:
            raise denied  # type: ignore[misc]
        os.close(fd)
        return None

    def busy(self, sid: str) -> bool:
        """True while some process (this one included) is running a turn of the session."""
        if not sid or Path(sid).name != sid:
            return False
        if not _CAN_LOCK or not self._lock_path(sid).exists():
            return False
        try:
            fd = os.open(self._lock_path(sid), os.O_RDWR)
        except OSError:
            return False
        try:
            # POSIX: a shared probe never blocks another probe or looks like a turn
            # to it. msvcrt only has exclusive locks: let go at once (claims retry).
            if not _try_lock(fd, shared=True):
                return True
            _unlock(fd)
        finally:
            os.close(fd)
        return False

    def list(self) -> list[dict[str, Any]]:
        metas = []
        for path in self.root.glob("*.meta.json"):
            try:
                meta = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(meta, dict):
                metas.append(meta)
        def updated(meta: dict[str, Any]) -> float:
            value = meta.get("updated")
            return value if isinstance(value, (int, float)) else 0

        return sorted(metas, key=updated, reverse=True)

    def delete(self, sid: str) -> None:
        """Delete a session. Raises SessionBusy while a process is running it."""
        if Path(sid).name != sid:
            return
        lock = self.claim(sid)  # held while deleting, so no turn starts meanwhile
        if lock is None:
            raise SessionBusy(sid)
        try:
            (self.root / f"{sid}.jsonl").unlink(missing_ok=True)
            (self.root / f"{sid}.meta.json").unlink(missing_ok=True)
        finally:
            lock.release()
        try:
            self._lock_path(sid).unlink(missing_ok=True)
        except OSError:  # Windows: another process has it open this moment
            pass


def _repair(session: Session) -> None:
    """A crash can leave tool calls without results; close them so the transcript is valid."""
    answered = set()
    for m in reversed(session.messages):
        if m.role == "tool":
            answered.add(m.tool_call_id)
            continue
        if m.role == "assistant":
            missing = [c for c in m.tool_calls if c.id not in answered]
            for c in missing:
                session.append(
                    Message(
                        role="tool",
                        tool_call_id=c.id,
                        name=c.name,
                        content="[interrupted: no result was recorded]",
                        is_error=True,
                    )
                )
        break
