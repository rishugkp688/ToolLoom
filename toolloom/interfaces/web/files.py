"""Filesystem helpers for the web UI: folder picker, file tree, search, git changes."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "dist", "build", ".next", ".cache", ".idea", ".tox", "target", "outputs",
}
MAX_PREVIEW = 400_000
IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".bmp", ".ico"}


def list_dirs(path: str | None) -> dict[str, Any]:
    """Directories under `path` (for choosing a workspace)."""
    base = Path(path or Path.home()).expanduser()
    if not base.is_dir():
        base = Path.home()
    base = base.resolve()
    dirs = []
    try:
        for entry in sorted(base.iterdir(), key=lambda p: p.name.lower()):
            if entry.is_dir() and not entry.name.startswith("."):
                dirs.append({"name": entry.name, "path": str(entry),
                             "git": (entry / ".git").exists()})
    except PermissionError:
        pass
    return {"path": str(base), "parent": str(base.parent) if base.parent != base else None,
            "dirs": dirs, "git": (base / ".git").exists(), "home": str(Path.home())}


def inside(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if target != root.resolve() and root.resolve() not in target.parents:
        raise PermissionError("path is outside the workspace")
    return target


def list_files(root: Path, rel: str = "") -> list[dict[str, Any]]:
    folder = inside(root, rel)
    out = []
    for entry in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if entry.name in (".git",):
            continue
        try:
            size = entry.stat().st_size if entry.is_file() else None
        except OSError:
            size = None
        out.append({"name": entry.name, "path": str(entry.relative_to(root.resolve())),
                    "dir": entry.is_dir(), "size": size})
    return out


def read_file(root: Path, rel: str) -> dict[str, Any]:
    target = inside(root, rel)
    if not target.is_file():
        raise FileNotFoundError(rel)
    size = target.stat().st_size
    info: dict[str, Any] = {"path": rel, "size": size}
    if target.suffix.lower() in IMAGE_TYPES:
        return info | {"image": True}
    with open(target, "rb") as fh:
        data = fh.read(MAX_PREVIEW + 1)
    if b"\x00" in data[:8192]:
        return info | {"binary": True}
    return info | {"content": data[:MAX_PREVIEW].decode("utf-8", "replace"),
                   "truncated": len(data) > MAX_PREVIEW}


_index_cache: dict[str, tuple[float, list[str]]] = {}


def _index(root: Path, limit: int = 30_000) -> list[str]:
    key = str(root)
    cached = _index_cache.get(key)
    if cached and time.time() - cached[0] < 15:
        return cached[1]
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        rel = os.path.relpath(dirpath, root)
        for name in filenames:
            files.append(name if rel == "." else os.path.join(rel, name).replace(os.sep, "/"))
            if len(files) >= limit:
                break
        if len(files) >= limit:
            break
    _index_cache[key] = (time.time(), files)
    return files


def search_files(root: Path, query: str, limit: int = 40) -> list[str]:
    """Fuzzy (subsequence) file search, best matches first."""
    q = query.lower().strip()
    files = _index(root.resolve())
    if not q:
        return files[:limit]
    scored = []
    for path in files:
        low = path.lower()
        name = low.rsplit("/", 1)[-1]
        if q in name:
            score = 0 + (0 if name.startswith(q) else 1) + len(path) / 1000
        elif q in low:
            score = 2 + len(path) / 1000
        else:
            pos, gaps = -1, 0
            for ch in q:
                nxt = low.find(ch, pos + 1)
                if nxt < 0:
                    break
                gaps += nxt - pos - 1
                pos = nxt
            else:
                scored.append((3 + gaps / 100, path))
            continue
        scored.append((score, path))
    scored.sort()
    return [p for _, p in scored[:limit]]


def _git(root: Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                             timeout=10, errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def git_branch(root: Path) -> str | None:
    head = root / ".git" / "HEAD"
    try:
        text = head.read_text().strip()
    except OSError:
        return None
    if text.startswith("ref:"):
        return text[4:].strip().removeprefix("refs/heads/")
    return text[:8]


def git_changes(root: Path, max_bytes: int = 400_000) -> dict[str, Any]:
    if _git(root, "rev-parse", "--is-inside-work-tree") is None:
        return {"git": False, "files": []}
    status = _git(root, "status", "--porcelain=v1", "-uall") or ""
    files = []
    for line in status.splitlines():
        if len(line) < 4:
            continue
        code, path = line[:2], line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip('"')
        if code.strip() == "??":
            diff = ""
            target = root / path
            try:
                small = target.is_file() and target.stat().st_size < 200_000
                raw = target.read_bytes() if small else b""
                if raw and b"\x00" not in raw[:8192]:
                    lines = raw.decode("utf-8", "replace").splitlines()
                    diff = (f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1,{len(lines)} @@\n"
                            + "".join(f"+{x}\n" for x in lines))
            except OSError:
                pass
            files.append({"path": path, "status": "added", "diff": diff})
            continue
        diff = _git(root, "diff", "HEAD", "--", path) or ""
        if len(diff) > max_bytes:
            diff = diff[:max_bytes] + "\n[diff truncated]"
        kind = {"M": "modified", "A": "added", "D": "deleted", "R": "renamed"}.get(
            code.strip()[:1], "modified")
        files.append({"path": path, "status": kind, "diff": diff})
    return {"git": True, "branch": git_branch(root), "files": files}
