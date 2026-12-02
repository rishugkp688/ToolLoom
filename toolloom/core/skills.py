"""Skill management: list, create, install (zip / SKILL.md / git or zip URL), delete.

A skill is a folder containing SKILL.md (YAML frontmatter with name + description,
then instructions) plus any scripts or resources it needs.
"""

from __future__ import annotations

import io
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import Any

from .prompt import _frontmatter, skill_dirs

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SCOPES = ("project", "project-claude", "global", "claude")
# An uploaded or downloaded archive is untrusted: bound what it may unpack to (checked
# against the sizes it declares, and again while unpacking, in case they lie).
MAX_ARCHIVE_BYTES = 100_000_000  # everything unpacked, and a download
MAX_ARCHIVE_FILE_BYTES = 25_000_000  # one unpacked file
MAX_ARCHIVE_FILES = 5_000


def _read_skill_md(path: Path) -> dict[str, str]:
    """A SKILL.md's frontmatter. Windows editors may start the file with a BOM."""
    return _frontmatter(path.read_text(encoding="utf-8-sig", errors="replace"))


def scoped_dirs(workspace: Path, home: Path) -> list[tuple[str, Path]]:
    return list(zip(SCOPES, skill_dirs(workspace, home), strict=True))


def target_dir(scope: str, workspace: Path, home: Path) -> Path:
    """Where new skills of `scope` go: "project" or "global" (anything else is an error,
    so a typo can't silently install a skill for every project)."""
    if scope not in ("project", "global"):
        raise ValueError(f"scope must be 'global' or 'project', not {scope!r}")
    return workspace / ".toolloom" / "skills" if scope == "project" else home / "skills"


def list_skills(workspace: Path, home: Path) -> list[dict[str, Any]]:
    seen, out = set(), []
    for scope, root in scoped_dirs(workspace, home):
        if not root.is_dir():
            continue
        for skill_md in sorted(root.glob("*/SKILL.md")):
            try:
                meta = _read_skill_md(skill_md)
            except OSError:  # a folder named SKILL.md, unreadable: not a skill to list
                continue
            name = meta.get("name") or skill_md.parent.name
            files = sorted(
                p.relative_to(skill_md.parent).as_posix() for p in skill_md.parent.rglob("*")
                if p.is_file() and p.name != "SKILL.md" and "__pycache__" not in p.parts
            )[:50]
            out.append({
                "name": name, "description": meta.get("description", ""), "scope": scope,
                "path": str(skill_md), "dir": str(skill_md.parent), "files": files,
                "shadowed": name in seen,
            })
            seen.add(name)
    return out


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:64] or "skill"


def render_skill_md(name: str, description: str, instructions: str) -> str:
    desc = " ".join(description.split())
    return f"---\nname: {name}\ndescription: {desc}\n---\n\n{instructions.strip()}\n"


def create_skill(root: Path, name: str, description: str, instructions: str,
                 files: dict[str, str] | None = None, overwrite: bool = False) -> Path:
    if not NAME_RE.match(name):
        raise ValueError("skill name must be lowercase letters, digits and dashes")
    if not description.strip():
        raise ValueError("a description is required (it tells the agent when to use the skill)")
    folder = root / name
    if folder.exists() and not overwrite:
        raise FileExistsError(f"skill {name!r} already exists at {folder}")
    targets = []  # checked before anything is written: a bad path leaves no half skill
    for rel, content in (files or {}).items():
        target = (folder / rel).resolve()
        if folder.resolve() not in target.parents:
            raise ValueError(f"file path escapes the skill folder: {rel}")
        targets.append((target, content))
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(render_skill_md(name, description, instructions),
                                     encoding="utf-8")
    for target, content in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return folder


def _skip(folder: str, names: list[str]) -> set[str]:
    """Leave out VCS and cache folders, and every symlink: an installed skill must not
    smuggle in files from elsewhere on the machine (say, a link to ~/.ssh)."""
    return {n for n in names
            if n in (".git", "__pycache__") or Path(folder, n).is_symlink()}


def _copy_skill_dirs(source: Path, root: Path, overwrite: bool) -> list[str]:
    """Copy every folder under `source` that contains a SKILL.md into `root`."""
    candidates = {p.parent for p in source.rglob("SKILL.md") if not p.is_symlink() and p.is_file()}
    plan: dict[str, Path] = {}
    for folder in sorted(candidates):
        if any(parent in candidates for parent in folder.parents):
            continue  # nested inside another skill
        name = slugify(_read_skill_md(folder / "SKILL.md").get("name") or folder.name)
        if name in plan:
            raise ValueError(f"two skills in the upload are both named {name!r}")
        plan[name] = folder
    if not plan:
        raise ValueError("no SKILL.md found in the upload")
    # Check every name before copying any: a conflict must not leave half an install.
    taken = [name for name in plan if (root / name).exists()]
    if taken and not overwrite:
        raise FileExistsError(f"skill {taken[0]!r} already exists — enable overwrite")
    for name, folder in plan.items():
        dest = root / name
        if dest.exists():
            _rmtree(dest)
        shutil.copytree(folder, dest, ignore=_skip)
    return list(plan)


def _rmtree(folder: Path) -> None:
    """shutil.rmtree that also removes read-only files (Windows refuses to otherwise)."""
    def force(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if sys.version_info >= (3, 12):
        shutil.rmtree(folder, onexc=force)
    else:  # pragma: no cover - Python 3.11
        shutil.rmtree(folder, onerror=force)


def install_archive(root: Path, filename: str, data: bytes, overwrite: bool = False) -> list[str]:
    root.mkdir(parents=True, exist_ok=True)
    if filename.lower().endswith(".md"):
        _check_size(len(data), len(data), "SKILL.md")
        text = data.decode("utf-8-sig", "replace")  # -sig: drop a BOM from Windows editors
        meta = _frontmatter(text)
        name = slugify(meta.get("name") or Path(filename).stem)
        if not meta.get("description"):
            raise ValueError("SKILL.md needs frontmatter with a description")
        dest = root / name
        if dest.exists() and not overwrite:
            raise FileExistsError(f"skill {name!r} already exists — enable overwrite")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "SKILL.md").write_text(text, encoding="utf-8")
        return [name]
    with tempfile.TemporaryDirectory() as tmp:
        try:
            archive = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as exc:
            raise ValueError("upload a .zip or a SKILL.md file") from exc
        base = Path(tmp).resolve()
        with archive:
            members = archive.infolist()
            if len(members) > MAX_ARCHIVE_FILES:
                raise ValueError(f"the archive has {len(members)} entries; the limit is "
                                 f"{MAX_ARCHIVE_FILES}")
            _check_size(sum(m.file_size for m in members), max(
                (m.file_size for m in members), default=0), "")
            total = 0
            for member in members:
                if stat.S_ISLNK(member.external_attr >> 16):
                    continue
                target = (base / member.filename).resolve()
                if base not in target.parents and target != base:
                    raise ValueError(f"unsafe path in archive: {member.filename}")
                try:
                    total = _unpack(archive, member, target, total)
                except (zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError,
                        RuntimeError, OSError) as exc:  # corrupt, unsupported, encrypted
                    raise ValueError(f"can't unpack {member.filename}: {exc}") from exc
        return _copy_skill_dirs(base, root, overwrite)


def _check_size(total: int, largest: int, name: str) -> None:
    if largest > MAX_ARCHIVE_FILE_BYTES:
        raise ValueError(f"{name or 'a file in the archive'} unpacks to over "
                         f"{MAX_ARCHIVE_FILE_BYTES / 1e6:.0f} MB, the limit for one file")
    if total > MAX_ARCHIVE_BYTES:
        raise ValueError(f"the archive unpacks to over {MAX_ARCHIVE_BYTES / 1e6:.0f} MB, "
                         "the limit for a skill")


def _unpack(archive: zipfile.ZipFile, member: zipfile.ZipInfo, target: Path, total: int) -> int:
    """Extract one member, counting the bytes actually written (a member's declared size
    can lie); return the running total."""
    if member.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return total
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    with archive.open(member) as src, open(target, "wb") as dst:
        while piece := src.read(1 << 20):
            size += len(piece)
            _check_size(total + size, size, member.filename)
            dst.write(piece)
    return total + size


def install_url(root: Path, url: str, overwrite: bool = False) -> list[str]:
    """Install from a git repository URL (optionally …/tree/<branch>/<subdir>) or a .zip URL."""
    if not re.match(r"^(https://|git@|ssh://)", url):
        raise ValueError("use an https://, ssh:// or git@ URL")
    root.mkdir(parents=True, exist_ok=True)
    if url.lower().split("?")[0].endswith(".zip"):
        import httpx

        data = bytearray()
        with httpx.stream("GET", url, follow_redirects=True, timeout=60) as response:
            response.raise_for_status()
            for piece in response.iter_bytes():
                data += piece
                if len(data) > MAX_ARCHIVE_BYTES:
                    raise ValueError(f"the download is over {MAX_ARCHIVE_BYTES / 1e6:.0f} MB")
        return install_archive(root, "skill.zip", bytes(data), overwrite)
    subdir = ""
    match = re.match(r"(https://github\.com/[^/]+/[^/]+?)(?:\.git)?/tree/([^/]+)/?(.*)$", url)
    branch = None
    if match:
        url, branch, subdir = match.group(1), match.group(2), match.group(3)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["git", "clone", "--depth", "1"] + (["--branch", branch] if branch else [])
        try:
            # No terminal prompts: a private repo must fail, not wait for a password.
            result = subprocess.run(
                cmd + ["--", url, tmp + "/repo"], capture_output=True, text=True,
                errors="replace", timeout=180, stdin=subprocess.DEVNULL,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except FileNotFoundError as exc:
            raise ValueError("git is not installed (needed to install from a repository)") from exc
        except subprocess.TimeoutExpired as exc:
            raise ValueError("git clone took over 3 minutes and was stopped") from exc
        if result.returncode != 0:
            raise ValueError(f"git clone failed: {result.stderr.strip()[:400]}")
        repo = (Path(tmp) / "repo").resolve()
        source = (repo / subdir).resolve()
        if not source.is_relative_to(repo):
            raise ValueError("skill folder must be inside the cloned repository")
        if not source.is_dir():
            raise ValueError(f"path {subdir!r} not found in the repository")
        return _copy_skill_dirs(source, root, overwrite)


def delete_skill(skill_md: Path, workspace: Path, home: Path) -> None:
    folder = skill_md.parent.resolve()
    roots = [r.resolve() for _, r in scoped_dirs(workspace, home)]
    if folder.parent not in roots or skill_md.name != "SKILL.md":
        raise PermissionError("not a skill folder ToolLoom manages")
    _rmtree(folder)


def check_skill_file(skill_md: Path, workspace: Path, home: Path) -> Path:
    resolved = skill_md.resolve()
    roots = [r.resolve() for _, r in scoped_dirs(workspace, home)]
    if resolved.name != "SKILL.md" or resolved.parent.parent not in roots:
        raise PermissionError("not a skill file ToolLoom manages")
    return resolved
