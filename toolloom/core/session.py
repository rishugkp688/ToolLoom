"""Append-only JSONL sessions. The file is the complete, human-readable transcript.

Entry types:
  {"type": "message", "message": {...}}
  {"type": "compaction", "summary": str, "first_kept": int}   # message index
  {"type": "prune", "indices": [int, ...]}                    # tool outputs hidden from the model
A sidecar ``<id>.meta.json`` holds title/workspace/model for fast listing.

Several processes can open the same session (the web UI, a subagent server started by
Codex or Claude Code). Only one may write it at a time: the process running a turn holds
an exclusive lock on ``<id>.lock`` (released by the OS if it dies). The others read it
without repairing it, and reload a copy the file has grown past.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..llm.types import Message

try:
    import fcntl
except ImportError:  # Windows: no cross-process lock, as before
    fcntl = None  # type: ignore[assignment]


class SessionBusy(RuntimeError):
    """The session is running a turn in another process."""

    def __init__(self, sid: str) -> None:
        super().__init__(
            f"session {sid} is running in another ToolLoom process (the web UI or a "
            "subagent server); wait for it to finish"
        )


class SessionLock:
    """An exclusive claim on a session for the duration of a turn."""

    def __init__(self, fd: int | None) -> None:
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # closing drops the flock
            self._fd = None

    __del__ = release  # a lock nobody holds any more must not block the session


@dataclass
class Compaction:
    summary: str
    first_kept: int


@dataclass
class Session:
    id: str
    path: Path
    meta: dict[str, Any]
    messages: list[Message] = field(default_factory=list)
    compaction: Compaction | None = None
    pruned: set[int] = field(default_factory=set)
    size: int = 0  # bytes of the transcript this copy has seen (its own writes included)

    @property
    def workspace(self) -> Path:
        return Path(self.meta["workspace"])

    def _write(self, entry: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            self.size = fh.tell()

    def stale(self) -> bool:
        """True when another process appended to the transcript since this copy read it."""
        try:
            return self.path.stat().st_size != self.size
        except OSError:
            return False

    def append(self, message: Message) -> int:
        self.messages.append(message)
        self._write({"type": "message", "ts": time.time(), "message": message.to_dict()})
        if message.role == "user" and not self.meta.get("title"):
            self.update_meta(title=_title(message.content))
        else:
            self.update_meta()
        return len(self.messages) - 1

    def add_compaction(self, summary: str, first_kept: int) -> None:
        self.compaction = Compaction(summary, first_kept)
        self._write(
            {"type": "compaction", "ts": time.time(), "summary": summary, "first_kept": first_kept}
        )

    def add_pruned(self, indices: set[int]) -> None:
        new = indices - self.pruned
        if new:
            self.pruned |= new
            self._write({"type": "prune", "ts": time.time(), "indices": sorted(new)})

    def update_meta(self, **changes: Any) -> None:
        self.meta.update(changes)
        self.meta["updated"] = time.time()
        self.meta["message_count"] = len(self.messages)
        self.path.with_suffix(".meta.json").write_text(json.dumps(self.meta, indent=2))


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
        may still be running in another process, so nothing is written."""
        if Path(sid).name != sid:
            raise KeyError(sid)
        path = self.root / f"{sid}.jsonl"
        if not path.exists():
            raise KeyError(sid)
        session = Session(id=sid, path=path, meta={})
        self._read(session, repair=repair)
        return session

    def reload(self, session: Session) -> None:
        """Re-read a session in place (another process changed it). It is repaired only
        when no process is running it."""
        self._read(session, repair=not self.busy(session.id))

    def _read(self, session: Session, *, repair: bool) -> None:
        path = session.path
        session.meta = json.loads(path.with_suffix(".meta.json").read_text())
        session.messages, session.compaction, session.pruned = [], None, set()
        last_line = b""
        with path.open("rb") as fh:
            for line in fh:
                last_line = line
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue  # tolerate a torn final line
                kind = entry.get("type")
                if kind == "message":
                    session.messages.append(Message.from_dict(entry["message"]))
                elif kind == "compaction":
                    session.compaction = Compaction(entry["summary"], entry["first_kept"])
                elif kind == "prune":
                    session.pruned |= set(entry["indices"])
            session.size = fh.tell()
        # A crash may omit the last newline, even after a complete JSON object.
        # Keep the original bytes and give the next record its own line.
        if not repair:
            return
        if last_line and not last_line.endswith(b"\n"):
            with path.open("ab") as fh:
                fh.write(b"\n")
                session.size = fh.tell()
        _repair(session)

    def _lock_path(self, sid: str) -> Path:
        return self.root / f"{sid}.lock"

    def claim(self, sid: str) -> SessionLock | None:
        """Lock the session for a turn, or None if another process is running it."""
        if fcntl is None:
            return SessionLock(None)
        fd = os.open(self._lock_path(sid), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return None
        return SessionLock(fd)

    def busy(self, sid: str) -> bool:
        """True while some process (this one included) is running a turn of the session."""
        if fcntl is None or not self._lock_path(sid).exists():
            return False
        try:
            fd = os.open(self._lock_path(sid), os.O_RDWR)
        except OSError:
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True
        finally:
            os.close(fd)
        return False

    def list(self) -> list[dict[str, Any]]:
        metas = []
        for path in self.root.glob("*.meta.json"):
            try:
                metas.append(json.loads(path.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(metas, key=lambda m: m.get("updated", 0), reverse=True)

    def delete(self, sid: str) -> None:
        if Path(sid).name == sid:
            (self.root / f"{sid}.jsonl").unlink(missing_ok=True)
            (self.root / f"{sid}.meta.json").unlink(missing_ok=True)
            self._lock_path(sid).unlink(missing_ok=True)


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
