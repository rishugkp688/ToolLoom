"""Filesystem helpers for the web UI: folder picker, file tree, search, git changes."""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", "dist", "build", ".next", ".cache", ".idea", ".tox", "target", "outputs",
}
# Hidden in the file tree: tool caches nobody browses (.venv, node_modules stay visible).
HIDDEN = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".DS_Store"}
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
    except OSError:  # unreadable, or gone meanwhile: show what was listed
        pass
    return {"path": str(base), "parent": str(base.parent) if base.parent != base else None,
            "dirs": dirs, "git": (base / ".git").exists(), "home": str(Path.home())}


_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
             *(f"LPT{i}" for i in range(1, 10))}


def safe_name(name: str, limit: int = 120) -> str:
    """An uploaded file's name, safe as one path segment on every OS: no folders,
    no characters Windows refuses (":" would also write an NTFS alternate data
    stream), no trailing dots or spaces, no device names, not too long."""
    name = name.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name).strip(" .")
    if name.split(".")[0].strip().upper() in _RESERVED:  # "CON.txt" is the console too
        name = f"_{name}"
    if len(name) > limit:
        suffix = Path(name).suffix[:16]
        name = name[:limit - len(suffix)].rstrip(" .") + suffix
    return name or "file"


def inside(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if target != root.resolve() and root.resolve() not in target.parents:
        raise PermissionError("path is outside the workspace")
    return target


def list_files(root: Path, rel: str = "") -> list[dict[str, Any]]:
    folder = inside(root, rel)
    out = []
    for entry in sorted(folder.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
        if entry.name in HIDDEN:
            continue
        try:
            size = entry.stat().st_size if entry.is_file() else None
        except OSError:
            size = None
        out.append({"name": entry.name, "path": entry.relative_to(root.resolve()).as_posix(),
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


# Workspaces can be cloned from anywhere: never let repo config run a program from
# these read-only queries (fsmonitor hooks, external diff tools, textconv filters, pagers).
_GIT_SAFE = ("-c", "core.fsmonitor=", "-c", "diff.external=", "-c", "core.pager=cat",
             "--no-pager", "--no-optional-locks", "--literal-pathspecs")


def _git_bytes(root: Path, *args: str) -> bytes | None:
    try:
        out = subprocess.run(["git", *_GIT_SAFE, *args], cwd=root, capture_output=True,
                             timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def _git(root: Path, *args: str) -> str | None:
    out = _git_bytes(root, *args)
    return None if out is None else out.decode("utf-8", "replace")


def git_branch(root: Path) -> str | None:
    head = root / ".git" / "HEAD"
    try:
        text = head.read_text().strip()
    except OSError:
        return None
    if text.startswith("ref:"):
        return text[4:].strip().removeprefix("refs/heads/")
    return text[:8]


def _status_entries(raw: bytes) -> list[tuple[str, str]]:
    """Parse `git status --porcelain=v1 -z`: [(XY, repo-relative path)]. A rename or
    copy is "XY new\\0old\\0"; the new path is the one kept."""
    fields = raw.split(b"\0")
    out: list[tuple[str, str]] = []
    i = 0
    while i < len(fields):
        field = fields[i]
        i += 1
        if len(field) < 4:
            continue
        code = field[:2].decode("ascii", "replace")
        out.append((code, field[3:].decode("utf-8", "replace")))
        if "R" in code or "C" in code:
            i += 1  # skip the original path
    return out


def _untracked_diff(root: Path, rel: str) -> str:
    """An all-added diff of an untracked file, read only inside the workspace."""
    try:
        if (root / rel).is_symlink():
            return ""
        target = inside(root, rel)  # also refuses a path through a symlinked folder
        if not target.is_file() or target.stat().st_size >= 200_000:
            return ""
        raw = target.read_bytes()
    except (OSError, PermissionError, ValueError):
        return ""
    if not raw or b"\x00" in raw[:8192]:
        return ""
    lines = raw.decode("utf-8", "replace").splitlines()
    return (f"--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1,{len(lines)} @@\n"
            + "".join(f"+{x}\n" for x in lines))


def git_changes(root: Path, max_bytes: int = 400_000) -> dict[str, Any]:
    """Uncommitted changes under the workspace, which may be a subfolder of a repo.
    Paths are workspace-relative."""
    prefix = _git(root, "rev-parse", "--show-prefix")
    if prefix is None:
        return {"git": False, "files": []}
    prefix = prefix.strip()  # "sub/dir/" when the workspace is inside the repo
    status = _git_bytes(root, "status", "--porcelain=v1", "-z", "-uall", "--", ".") or b""
    files = []
    for code, repo_path in _status_entries(status):
        if prefix and not repo_path.startswith(prefix):
            continue
        path = repo_path[len(prefix):]
        if code == "??":
            files.append({"path": path, "status": "added", "diff": _untracked_diff(root, path)})
            continue
        diff = _git(root, "diff", "--no-ext-diff", "--no-textconv", "--relative", "HEAD",
                    "--", path) or ""
        if len(diff) > max_bytes:
            diff = diff[:max_bytes] + "\n[diff truncated]"
        kind = {"M": "modified", "A": "added", "D": "deleted", "R": "renamed"}.get(
            code.strip()[:1], "modified")
        files.append({"path": path, "status": kind, "diff": diff})
    branch = git_branch(root) or (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    return {"git": True, "branch": branch or None, "files": files}
