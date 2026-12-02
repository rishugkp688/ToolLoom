"""File checkpoints: snapshots of the workspace, so a turn's changes can be undone.

Each workspace gets a shadow git repository in ``~/.toolloom/checkpoints/`` whose work
tree is the workspace. It never touches the project's own ``.git`` and works in folders
that aren't repositories. The whole workspace is snapshotted, not just files changed by
``write``/``edit``: most changes come from ``python``, ``sh()`` and scripts.

A snapshot respects ``.gitignore`` plus a few defaults (virtualenvs, ``node_modules``,
caches, ToolLoom's spilled outputs). It skips files over ``max_file_bytes``, links,
cloud-only placeholders (reading those would download them) and files another program
has locked, and records which ones it skipped in the commit message, so a restore
never mistakes them for new files or brings back a stale copy. A workspace with more
than ``max_files`` files, or a machine without git, gets no checkpoints. Each session's
snapshots hang off one ref, ``refs/toolloom/<session id>``, so git never collects them.

Git runs isolated from the user's configuration: no system or global config, no hooks,
no fsmonitor, and every attribute that could change bytes (``text``, ``eol``,
``filter``…) is unset, so files come back exactly as they were.

Restores are per file: only the paths the agent changed are put back, so edits to other
files survive. A restore never follows a link, never removes a folder that still holds
other files, and reports each path it couldn't handle instead of giving up.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .session import _try_lock, _unlock

DEFAULT_EXCLUDES = (
    ".git/", "node_modules/", ".venv/", "venv/", "__pycache__/", "*.pyc",
    ".mypy_cache/", ".pytest_cache/", ".ruff_cache/", ".tox/",
    ".toolloom/outputs/", ".toolloom/bg/",
)
# Bytes in, the same bytes out: no line-ending, filter or encoding conversion.
ATTRIBUTES = "* -text -eol -filter -ident -working-tree-encoding -diff -merge\n"
# Windows cloud placeholders (OneDrive "online-only" files): reading downloads them.
_CLOUD_ONLY = 0x400000 | 0x40000  # FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS | _RECALL_ON_OPEN
_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
_LOCK_WAIT = 60  # seconds to wait for another process's snapshot before skipping one
_SLACK = 2.0  # seconds: file times vs. commit times (commit times have 1 s resolution)
# Files `git add --ignore-errors` couldn't read: "error: open("x"): …", "unable to index file 'x'"
_ADD_ERROR = re.compile(r"""error: (?:open\("(.+?)"\)|unable to index file '(.+?)')""")


class CheckpointError(RuntimeError):
    pass


class _Off(Exception):
    """Checkpoints can't work in this workspace at all (too big, no git)."""


@dataclass
class Change:
    path: str  # relative to the workspace, with "/"
    action: str  # "restore" (overwrite), "create" (it was deleted) or "delete" (it was new)


def _workspace_key(workspace: Path) -> str:
    text = str(workspace.resolve())
    if sys.platform == "win32":
        text = text.lower()
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _split(out: bytes) -> list[str]:
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def _born(st: os.stat_result) -> float:
    """When a file was created, where the OS says so; else when it last changed."""
    birth = getattr(st, "st_birthtime", None)
    if birth is None and sys.platform == "win32":
        birth = st.st_ctime  # creation time on Windows
    return birth if birth is not None else st.st_mtime


class Checkpoints:
    """The checkpoint store of one workspace. Methods block (they run git): call them
    with ``asyncio.to_thread``. Safe to share between sessions and processes; hold
    ``locked()`` to make several calls one step (a restore)."""

    def __init__(
        self, workspace: Path, root: Path, *, max_files: int = 20_000,
        max_file_bytes: int = 10_000_000,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.git_dir = Path(root) / f"{_workspace_key(self.workspace)}.git"
        # ToolLoom's home (checkpoints/ is in it): excluded when it's inside the workspace
        self.home = Path(root).resolve().parent
        self.max_files = max_files
        self.max_file_bytes = max_file_bytes
        self.disabled: str | None = None  # why checkpoints can't work here (permanent)
        self.error: str | None = None  # why the latest snapshot was skipped (transient)
        self._told: set[str] = set()
        self._ready = False
        self._lock = _WorkspaceLock(self.git_dir.with_suffix(".lock"))
        self._info: dict[str, tuple[float, frozenset[str]]] = {}  # commit -> (time, skipped)

    # -- plumbing --------------------------------------------------------------------

    def _run(self, *args: str, stdin: bytes | None = None,
             ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(
            GIT_DIR=str(self.git_dir), GIT_WORK_TREE=str(self.workspace),
            GIT_LITERAL_PATHSPECS="1", GIT_TERMINAL_PROMPT="0",
            GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
            GIT_AUTHOR_NAME="ToolLoom", GIT_AUTHOR_EMAIL="toolloom@localhost",
            GIT_COMMITTER_NAME="ToolLoom", GIT_COMMITTER_EMAIL="toolloom@localhost",
        )
        isolated = ["-c", "safe.directory=*", "-c", "core.fsmonitor=false",
                    "-c", f"core.hooksPath={self.git_dir / 'no-hooks'}"]
        try:
            # Never inherit our stdin: under a stdio MCP server it is the protocol pipe,
            # and on Windows git would block on it until the next message arrives.
            feed = {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}
            proc = subprocess.run(
                ["git", *isolated, *args], capture_output=True, env=env,
                cwd=self.workspace, timeout=120, creationflags=_NO_WINDOW, **feed,
            )
        except OSError as exc:
            if not self.workspace.is_dir():  # also FileNotFoundError: cwd is gone
                raise CheckpointError(
                    f"the workspace folder no longer exists: {self.workspace}") from exc
            if isinstance(exc, FileNotFoundError):
                raise _Off("git is not installed") from exc
            raise CheckpointError(f"git {args[0]} could not start: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise CheckpointError(f"git {args[0]} timed out") from exc
        if proc.returncode not in ok:
            err = proc.stderr.decode("utf-8", "replace").strip()
            raise CheckpointError(f"git {args[0]} failed: {err[-500:]}")
        return proc

    def _git(self, *args: str, stdin: bytes | None = None) -> bytes:
        return self._run(*args, stdin=stdin).stdout

    def locked(self) -> _WorkspaceLock:
        """Hold the workspace's lock (re-entrant in one thread, exclusive across
        threads and processes). Snapshots and restores take it themselves."""
        return self._lock

    def _ensure(self) -> None:
        if self._ready and (self.git_dir / "HEAD").exists():
            return  # (a store deleted meanwhile is recreated: later snapshots still work)
        if not (self.git_dir / "HEAD").exists():
            self.git_dir.parent.mkdir(parents=True, exist_ok=True)
            self._git("init", "-q", "--template=")  # no sample hooks
            for key, value in (("core.autocrlf", "false"), ("core.longpaths", "true"),
                               ("core.quotepath", "false"), ("core.symlinks", "false"),
                               ("gc.auto", "0"), ("commit.gpgsign", "false")):
                self._git("config", key, value)
        info = self.git_dir / "info"
        info.mkdir(exist_ok=True)
        excludes = list(DEFAULT_EXCLUDES)
        try:  # never snapshot (or restore) the shadow repo or sessions themselves
            excludes.append("/" + self.home.relative_to(self.workspace).as_posix() + "/")
        except ValueError:
            pass  # the usual case: the home is outside the workspace
        (info / "exclude").write_text("\n".join(excludes) + "\n", encoding="utf-8")
        (info / "attributes").write_text(ATTRIBUTES, encoding="utf-8")
        (self.git_dir / "toolloom-workspace").write_text(str(self.workspace), encoding="utf-8")
        self._ready = True

    def notice(self) -> str | None:
        """Why checkpoints are off, or why a snapshot was skipped: each reason once
        (for a ``notice`` event)."""
        if self.disabled:
            text = f"File checkpoints are off for this workspace: {self.disabled}"
        elif self.error:
            text = f"A file checkpoint was skipped: {self.error}"
        else:
            return None
        if text in self._told:
            return None
        self._told.add(text)
        return text

    def problem(self) -> str | None:
        return self.disabled or self.error

    # -- snapshots -------------------------------------------------------------------

    def _candidates(self) -> tuple[list[str], list[str]]:
        """(paths to stage, paths that exist but aren't snapshotted)."""
        paths = _split(self._git("ls-files", "-z", "--cached", "--others", "--exclude-standard"))
        paths = sorted(set(paths))
        if len(paths) > self.max_files:
            raise _Off(f"more than {self.max_files:,} files")
        keep, skipped = [], []
        for rel in paths:
            try:
                st = os.lstat(self.workspace / rel)
            except FileNotFoundError:
                keep.append(rel)  # deleted: staging it records the deletion
                continue
            except OSError:
                skipped.append(rel)
                continue
            if (stat.S_ISDIR(st.st_mode)
                    and not getattr(st, "st_file_attributes", 0) & 0x400):  # not a junction
                keep.append(rel)  # a file that became a folder: staging records the deletion
                continue
            if (not stat.S_ISREG(st.st_mode) or st.st_size > self.max_file_bytes
                    or getattr(st, "st_file_attributes", 0) & _CLOUD_ONLY):
                skipped.append(rel)  # links, huge files, online-only files
                continue
            keep.append(rel)
        return keep, skipped

    def _stage(self) -> list[str]:
        """Bring the shadow index up to date with the workspace; return the paths that
        exist but weren't snapshotted. Those are taken out of the index: an older copy
        left there would look unchanged, and a restore could put it over the file."""
        for attempt in range(3):
            paths, skipped = self._candidates()
            if paths:
                try:
                    # --ignore-errors: a file another program has locked (Windows) is
                    # listed as skipped instead of failing the whole snapshot (exit 1).
                    proc = self._run("add", "-A", "--ignore-errors", "--pathspec-from-file=-",
                                     "--pathspec-file-nul", ok=(0, 1),
                                     stdin="\0".join(paths).encode("utf-8", "surrogateescape"))
                except CheckpointError as exc:
                    # A file vanished between listing and adding (a bg() job's temp file).
                    if "did not match" not in str(exc) or attempt == 2:
                        raise
                    continue
                err = proc.stderr.decode("utf-8", "surrogateescape")
                skipped += [a or b for a, b in _ADD_ERROR.findall(err)]
            if skipped:
                self._git("update-index", "-z", "--force-remove", "--stdin",
                          stdin="\0".join(skipped).encode("utf-8", "surrogateescape"))
            return skipped
        return []

    def snapshot(self, ref: str, message: str = "") -> str | None:
        """Snapshot the workspace onto ``refs/toolloom/<ref>``. Returns the commit, or
        None (see ``problem()``) when checkpoints are off or this snapshot failed."""
        if self.disabled:
            return None
        try:
            with self.locked():
                self._ensure()
                # We hold the cross-process lock, so an index.lock is left over from a
                # git process that was killed: it would fail every snapshot from now on.
                (self.git_dir / "index.lock").unlink(missing_ok=True)
                skipped = self._stage()
                tree = self._git("write-tree").decode().strip()
                full = f"refs/toolloom/{ref}"
                parent = self._ref(full)  # read under the lock: another process may own it next
                text = (message or "checkpoint") + "\n\n" + json.dumps({"skipped": skipped})
                args = ["commit-tree", tree, "-m", text]
                if parent:
                    args += ["-p", parent]
                commit = self._git(*args).decode().strip()
                self._git("update-ref", full, commit)
                self.error = None
                return commit
        except _Off as exc:
            self.disabled = str(exc)
        except Exception as exc:  # noqa: BLE001 - never break a turn over a snapshot
            self.error = str(exc) if isinstance(exc, CheckpointError) else (
                f"{type(exc).__name__}: {exc}")
        return None

    def _ref(self, full: str) -> str | None:
        try:
            return self._git("rev-parse", "-q", "--verify", full + "^{commit}").decode().strip()
        except CheckpointError:
            return None

    def drop(self, ref: str) -> None:
        """Forget a session's snapshots (when the session is deleted)."""
        if not (self.git_dir / "HEAD").exists():
            return
        try:
            with self.locked():
                self._git("update-ref", "-d", f"refs/toolloom/{ref}")
        except (CheckpointError, _Off):
            pass

    # -- comparing and restoring -----------------------------------------------------

    def changed(self, a: str, b: str) -> set[str]:
        """Paths that differ between two snapshots."""
        if a == b:
            return set()
        return set(_split(self._git("diff-tree", "-r", "-z", "--no-renames", "--name-only", a, b)))

    def _files(self, commit: str) -> set[str]:
        return set(_split(self._git("ls-tree", "-r", "-z", "--name-only", commit)))

    def _details(self, commit: str) -> tuple[float, frozenset[str]]:
        """(commit time, paths that existed but weren't snapshotted)."""
        if commit not in self._info:
            out = self._git("log", "-1", "--format=%ct%n%B", commit).decode("utf-8", "replace")
            when, _, body = out.partition("\n")
            skipped: list[str] = []
            for line in body.splitlines():
                if line.startswith('{"skipped"'):
                    try:
                        skipped = json.loads(line)["skipped"]
                    except (ValueError, KeyError):
                        pass
            self._info[commit] = (float(when or 0), frozenset(skipped))
        return self._info[commit]

    def plan(self, target: str, paths: set[str], now: str) -> tuple[list[Change], list[str]]:
        """What restoring ``paths`` to ``target`` would do, given the snapshot ``now``
        of the current state, plus warnings for paths it won't touch. Paths already as
        in ``target`` are left out."""
        differ = self.changed(target, now)
        paths = paths & differ
        if not paths:
            return [], []
        when, skipped = self._details(target)
        skipped_now = self._details(now)[1]
        # A path missing from the target is new, unless ignore rules changed since: then
        # it may have existed and been ignored at the time (checked by its age).
        ignores_changed = any(p.rsplit("/", 1)[-1] == ".gitignore" for p in differ)
        in_target, in_now = self._files(target), self._files(now)
        changes, warnings = [], []
        for p in sorted(paths):
            if p in skipped:
                warnings.append(f"{p}: it wasn't snapshotted then (a link, too big, online-only "
                                "or locked), so it is left as it is")
                continue
            if p in skipped_now:
                warnings.append(f"{p}: it can't be snapshotted now (a link, too big, "
                                "online-only or locked), so it is left as it is")
                continue
            if p in in_target:
                changes.append(Change(p, "restore" if p in in_now else "create"))
                continue
            try:
                st = os.lstat(self.workspace / p)
            except FileNotFoundError:
                continue
            except OSError as exc:
                warnings.append(f"{p}: {exc}")
                continue
            if not stat.S_ISREG(st.st_mode):
                warnings.append(f"{p}: not a regular file, so it is left as it is")
            elif ignores_changed and _born(st) < when - _SLACK:
                # Older than the snapshot but not in it: it existed then and wasn't
                # tracked (ignored at the time, say), so it isn't a new file.
                warnings.append(f"{p}: it existed then but wasn't snapshotted, so it is kept")
            else:
                changes.append(Change(p, "delete"))
        return changes, warnings

    def apply(self, target: str, changes: list[Change]) -> list[str]:
        """Put each changed path back as it is in ``target``. Returns a message for each
        path it couldn't handle; the others are done."""
        root = self.workspace
        failed: list[str] = []
        with self.locked():
            kept_dirs = {str(Path(p).parent).replace("\\", "/") for p in self._files(target)}
            kept_dirs = {d for p in kept_dirs for d in _ancestors(p)}
            # Deletes first, deepest first: a restored file may need a deleted one's place.
            for c in sorted((c for c in changes if c.action == "delete"),
                            key=lambda c: c.path.count("/"), reverse=True):
                problem = self._delete(root, c.path, kept_dirs)
                if problem:
                    failed.append(f"{c.path}: {problem}")
            ready = []
            for c in changes:
                if c.action == "delete":
                    continue
                problem = _blocked(root, c.path)
                if problem:
                    failed.append(f"{c.path}: {problem}")
                else:
                    ready.append(c.path)
            if ready:
                try:
                    self._checkout(target, ready)
                except CheckpointError:  # find out which ones: one at a time
                    for p in ready:
                        try:
                            self._checkout(target, [p])
                        except CheckpointError as exc:
                            failed.append(f"{p}: {exc}")
        return failed

    def _checkout(self, target: str, paths: list[str]) -> None:
        self._git("checkout", target, "--pathspec-from-file=-", "--pathspec-file-nul",
                  stdin="\0".join(paths).encode("utf-8", "surrogateescape"))

    @staticmethod
    def _delete(root: Path, rel: str, kept_dirs: set[str]) -> str | None:
        """Delete one file the agent created, never through a link. Then remove the
        folders it leaves empty, unless they existed at the target."""
        try:
            parent = (root / rel).parent.resolve()
        except OSError as exc:
            return str(exc)
        if not parent.is_relative_to(root):
            return "it is outside the workspace (through a link), so it is kept"
        # A folder on the way is a link or junction: the file there is someone else's.
        if os.path.normcase(str(parent)) != os.path.normcase(str((root / rel).parent)):
            return "its folder is a link, so it is kept"
        path = parent / Path(rel).name
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return None  # already gone
        except OSError as exc:
            return str(exc)
        if not stat.S_ISREG(st.st_mode):
            return "not a regular file, so it is kept"
        try:
            path.unlink()
        except OSError as exc:
            return str(exc)
        folder = Path(rel).parent
        while str(folder) not in (".", "") and folder.as_posix() not in kept_dirs:
            try:
                (root / folder).rmdir()  # only if empty
            except OSError:
                break
            folder = folder.parent
        return None


def _ancestors(rel: str) -> list[str]:
    parts = [] if rel in (".", "") else rel.split("/")
    return ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]


def _blocked(root: Path, rel: str) -> str | None:
    """Why writing ``rel`` would destroy something: a folder where the file goes (git
    would delete it with everything in it), or a link or file where a folder goes."""
    path = root / rel
    if path.is_dir() and not path.is_symlink():
        return "a folder is in its place now, so it is left as it is"
    current = root
    for part in Path(rel).parts[:-1]:
        current = current / part
        try:
            st = os.lstat(current)
        except FileNotFoundError:
            return None  # git creates the rest
        except OSError as exc:
            return str(exc)
        if not stat.S_ISDIR(st.st_mode) or getattr(st, "st_file_attributes", 0) & 0x400:
            return f"{current.relative_to(root).as_posix()} is a file or a link now"
    return None


def turn_commits(entries: list[dict]) -> dict[str, dict[str, str]]:
    """{turn id: {"before": commit, "after": commit}} from a session's entries."""
    out: dict[str, dict[str, str]] = {}
    for e in entries:
        if e.get("type") == "checkpoint" and e.get("turn") and e.get("commit"):
            out.setdefault(e["turn"], {}).setdefault(e.get("phase", ""), e["commit"])
    return out


def active_restores(entries: list[dict]) -> list[dict]:
    """Restores (undos and rewinds of files) that no redo has reverted, oldest first."""
    restores = [e for e in entries if e.get("type") == "restore"]
    redone = {e["redo"] for e in restores if e.get("redo")}
    return [e for e in restores if not e.get("redo") and e.get("id") not in redone]


def redoable(entries: list[dict]) -> dict | None:
    """The latest restore, if nothing has run since (a new turn makes redo unsafe)."""
    for e in reversed(entries):
        if e.get("type") == "checkpoint":
            return None
        if e.get("type") == "restore":
            return None if e.get("redo") else e
    return None


class _WorkspaceLock:
    """Re-entrant within a thread, exclusive across threads and processes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._local = threading.RLock()
        self._depth = 0
        self._fd: int | None = None

    def __enter__(self) -> _WorkspaceLock:
        self._local.acquire()
        if self._depth == 0:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
                deadline = time.monotonic() + _LOCK_WAIT
                while not _try_lock(fd):
                    if time.monotonic() > deadline:
                        os.close(fd)
                        raise CheckpointError(
                            "another ToolLoom process is still snapshotting this workspace")
                    time.sleep(0.05)
                self._fd = fd
            except BaseException:
                self._local.release()
                raise
        self._depth += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self._depth -= 1
        if self._depth == 0 and self._fd is not None:
            _unlock(self._fd)
            os.close(self._fd)
            self._fd = None
        self._local.release()
