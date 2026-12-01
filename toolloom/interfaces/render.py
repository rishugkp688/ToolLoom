"""Shared helpers for presenting tool calls compactly in any interface."""

from __future__ import annotations

import json
import re
from typing import Any

# C0 controls except tab and newline, DEL, and C1 controls (CSI is \x9b). Model text,
# tool arguments and results can carry terminal escape sequences that would move the
# cursor, rewrite earlier lines or change the window title.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def sanitize(text: Any) -> str:
    """`text` with terminal control characters removed (\\n and \\t are kept)."""
    return _CONTROL.sub("", str(text))


def describe_call(name: str, args: dict[str, Any]) -> str:
    if name in ("read", "write", "edit") and "path" in args:
        extra = ""
        if name == "write":
            extra = f" ({len(str(args.get('content', '')).splitlines())} lines)"
        elif name == "read" and args.get("offset", 1) != 1:
            extra = f" @{sanitize(args['offset'])}"
        return f"{sanitize(args['path'])}{extra}"
    if name == "python":
        code = sanitize(args.get("code", "")).strip()
        lines = code.splitlines() or [""]
        more = f"  (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        return lines[0][:100] + more
    text = sanitize(json.dumps(args, ensure_ascii=False))
    return text if len(text) < 120 else text[:117] + "..."


def full_call(name: str, args: dict[str, Any]) -> str:
    """Everything a tool call will do, for an approval prompt: the whole code for
    python, the whole arguments otherwise (control characters removed)."""
    if name == "python":
        return sanitize(args.get("code", "")).strip("\n")
    return sanitize(json.dumps(args, ensure_ascii=False, indent=2))


def preview(text: str, lines: int = 6, width: int = 160) -> str:
    rows = sanitize(text).rstrip().splitlines()
    shown = [r if len(r) <= width else r[: width - 1] + "…" for r in rows[:lines]]
    if len(rows) > lines:
        shown.append(f"… (+{len(rows) - lines} lines)")
    return "\n".join(shown)
