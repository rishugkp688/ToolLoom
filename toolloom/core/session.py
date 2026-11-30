"""Append-only JSONL sessions. The file is the complete, human-readable transcript.

Entry types:
  {"type": "message", "message": {...}}
  {"type": "compaction", "summary": str, "first_kept": int}   # message index
  {"type": "prune", "indices": [int, ...]}                    # tool outputs hidden from the model
A sidecar ``<id>.meta.json`` holds title/workspace/model for fast listing.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..llm.types import Message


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

    @property
    def workspace(self) -> Path:
        return Path(self.meta["workspace"])

    def _write(self, entry: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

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
        meta = json.loads(path.with_suffix(".meta.json").read_text())
        session = Session(id=sid, path=path, meta=meta)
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
        # A crash may omit the last newline, even after a complete JSON object.
        # Keep the original bytes and give the next record its own line.
        if not repair:
            return session
        if last_line and not last_line.endswith(b"\n"):
            with path.open("ab") as fh:
                fh.write(b"\n")
        _repair(session)
        return session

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
