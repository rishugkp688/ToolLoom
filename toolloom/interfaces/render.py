"""Shared helpers for presenting tool calls compactly in any interface."""

from __future__ import annotations

import json
from typing import Any


def describe_call(name: str, args: dict[str, Any]) -> str:
    if name in ("read", "write", "edit") and "path" in args:
        extra = ""
        if name == "write":
            extra = f" ({len(str(args.get('content', '')).splitlines())} lines)"
        elif name == "read" and args.get("offset", 1) != 1:
            extra = f" @{args['offset']}"
        return f"{args['path']}{extra}"
    if name == "python":
        code = str(args.get("code", "")).strip()
        lines = code.splitlines() or [""]
        more = f"  (+{len(lines) - 1} lines)" if len(lines) > 1 else ""
        return lines[0][:100] + more
    text = json.dumps(args, ensure_ascii=False)
    return text if len(text) < 120 else text[:117] + "..."


def preview(text: str, lines: int = 6, width: int = 160) -> str:
    rows = text.rstrip().splitlines()
    shown = [r if len(r) <= width else r[: width - 1] + "…" for r in rows[:lines]]
    if len(rows) > lines:
        shown.append(f"… (+{len(rows) - lines} lines)")
    return "\n".join(shown)
