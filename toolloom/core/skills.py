"""Skill management: list, create, install (zip / SKILL.md / git or zip URL), delete.

A skill is a folder containing SKILL.md (YAML frontmatter with name + description,
then instructions) plus any scripts or resources it needs.
"""

from __future__ import annotations

import io
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from .prompt import _frontmatter, skill_dirs

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
SCOPES = ("project", "project-claude", "global", "claude")


def scoped_dirs(workspace: Path, home: Path) -> list[tuple[str, Path]]:
    return list(zip(SCOPES, skill_dirs(workspace, home), strict=True))


def target_dir(scope: str, workspace: Path, home: Path) -> Path:
    return workspace / ".toolloom" / "skills" if scope == "project" else home / "skills"


def list_skills(workspace: Path, home: Path) -> list[dict[str, Any]]:
    seen, out = set(), []
    for scope, root in scoped_dirs(workspace, home):
        if not root.is_dir():
            continue
        for skill_md in sorted(root.glob("*/SKILL.md")):
            meta = _frontmatter(skill_md.read_text(encoding="utf-8", errors="replace"))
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
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(render_skill_md(name, description, instructions),
                                     encoding="utf-8")
    for rel, content in (files or {}).items():
        target = (folder / rel).resolve()
        if folder.resolve() not in target.parents:
            raise ValueError(f"file path escapes the skill folder: {rel}")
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
    installed = []
    candidates = {p.parent for p in source.rglob("SKILL.md") if not p.is_symlink() and p.is_file()}
    for folder in sorted(candidates):
        if any(parent in candidates for parent in folder.parents):
            continue  # nested inside another skill
        meta = _frontmatter((folder / "SKILL.md").read_text(encoding="utf-8", errors="replace"))
        name = slugify(meta.get("name") or folder.name)
        dest = root / name
        if dest.exists():
            if not overwrite:
                raise FileExistsError(f"skill {name!r} already exists — enable overwrite")
            shutil.rmtree(dest)
        shutil.copytree(folder, dest, ignore=_skip)
        installed.append(name)
    if not installed:
        raise ValueError("no SKILL.md found in the upload")
    return installed


def install_archive(root: Path, filename: str, data: bytes, overwrite: bool = False) -> list[str]:
    root.mkdir(parents=True, exist_ok=True)
    if filename.lower().endswith(".md"):
        text = data.decode("utf-8", "replace")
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
            for member in archive.infolist():
                if stat.S_ISLNK(member.external_attr >> 16):
                    continue
                target = (base / member.filename).resolve()
                if base not in target.parents and target != base:
                    raise ValueError(f"unsafe path in archive: {member.filename}")
                archive.extract(member, base)
        return _copy_skill_dirs(base, root, overwrite)


def install_url(root: Path, url: str, overwrite: bool = False) -> list[str]:
    """Install from a git repository URL (optionally …/tree/<branch>/<subdir>) or a .zip URL."""
    if not re.match(r"^(https://|git@|ssh://)", url):
        raise ValueError("use an https://, ssh:// or git@ URL")
    root.mkdir(parents=True, exist_ok=True)
    if url.lower().split("?")[0].endswith(".zip"):
        import httpx

        response = httpx.get(url, follow_redirects=True, timeout=60)
        response.raise_for_status()
        return install_archive(root, "skill.zip", response.content, overwrite)
    subdir = ""
    match = re.match(r"(https://github\.com/[^/]+/[^/]+?)(?:\.git)?/tree/([^/]+)/?(.*)$", url)
    branch = None
    if match:
        url, branch, subdir = match.group(1), match.group(2), match.group(3)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["git", "clone", "--depth", "1"] + (["--branch", branch] if branch else [])
        result = subprocess.run(cmd + ["--", url, tmp + "/repo"], capture_output=True,
                                text=True, timeout=180)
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
    shutil.rmtree(folder)


def check_skill_file(skill_md: Path, workspace: Path, home: Path) -> Path:
    resolved = skill_md.resolve()
    roots = [r.resolve() for _, r in scoped_dirs(workspace, home)]
    if resolved.name != "SKILL.md" or resolved.parent.parent not in roots:
        raise PermissionError("not a skill file ToolLoom manages")
    return resolved
