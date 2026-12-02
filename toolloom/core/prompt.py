"""System prompt assembly: skills, toolbox, project instructions, tool guidance."""

from __future__ import annotations

import ast
import datetime as _dt
import platform
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md", ".toolloom/AGENTS.md")
MAX_INSTRUCTION_CHARS = 20_000


@dataclass
class Skill:
    name: str
    description: str
    path: Path  # the SKILL.md file


def skill_dirs(workspace: Path, home: Path) -> list[Path]:
    """Highest priority first. `.claude/skills` is read too, so existing skills just work."""
    return [
        workspace / ".toolloom" / "skills",
        workspace / ".claude" / "skills",
        home / "skills",
        Path.home() / ".claude" / "skills",
    ]


def discover_skills(dirs: list[Path]) -> list[Skill]:
    found: dict[str, Skill] = {}
    for root in dirs:
        if not root.is_dir():
            continue
        for skill_md in sorted(root.glob("*/SKILL.md")):
            try:
                meta = _frontmatter(skill_md.read_text(encoding="utf-8", errors="replace"))
            except OSError:  # a folder by that name, or locked: a skill must not stop a turn
                continue
            name = meta.get("name") or skill_md.parent.name
            if name not in found:
                found[name] = Skill(name, meta.get("description", ""), skill_md.resolve())
    return list(found.values())


def _frontmatter(text: str) -> dict[str, str]:
    text = text.removeprefix("\ufeff").replace("\r\n", "\n")  # Notepad's BOM, CRLF files
    match = re.match(r"^---\s*\n(.*?)\n---", text, re.S)
    if not match:
        return {}
    meta: dict[str, str] = {}
    key = None
    for line in match.group(1).splitlines():
        kv = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if kv:
            key, value = kv.group(1), kv.group(2).strip()
            meta[key] = value.strip("\"'") if value not in ("|", ">", ">-", "|-") else ""
        elif key and line.startswith((" ", "\t")):
            meta[key] = (meta[key] + " " + line.strip()).strip()
    return meta


def toolbox_dirs(workspace: Path, home: Path) -> list[Path]:
    return [workspace / ".toolloom" / "tools", home / "tools"]


def discover_toolbox(dirs: list[Path]) -> list[tuple[str, str, Path]]:
    found: dict[str, tuple[str, str, Path]] = {}
    for root in dirs:
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*.py")):
            if path.stem.startswith("_") or path.stem in found:
                continue
            try:
                doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
            except (SyntaxError, UnicodeDecodeError, ValueError):
                doc = "(module has a syntax error)"
            except OSError:
                continue
            found[path.stem] = (path.stem, doc.strip().splitlines()[0] if doc else "", path)
    return list(found.values())


def project_instructions(workspace: Path, home: Path) -> list[tuple[Path, str]]:
    out = []
    candidates = [home / "AGENTS.md"] + [workspace / name for name in INSTRUCTION_FILES]
    seen = set()
    for path in candidates:
        if path.is_file() and path.resolve() not in seen:
            seen.add(path.resolve())
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:  # locked or unreadable right now
                continue
            if len(text) > MAX_INSTRUCTION_CHARS:
                text = text[:MAX_INSTRUCTION_CHARS] + "\n[... truncated]"
            out.append((path, text))
    return out


# (executable, label) probed on PATH for the Environment section.
PROGRAMS = (
    ("bash", "bash"),
    ("git", "git"),
    ("uv", "uv"),
    ("node", "node"),
    ("npm", "npm"),
    ("npx", "npx"),
    ("docker", "docker"),
)


def available_programs() -> str:
    """Probed on every prompt build so a newly installed program shows up next step."""
    found = [label for exe, label in PROGRAMS if shutil.which(exe)]
    missing = [label for exe, label in PROGRAMS if not shutil.which(exe)]
    playwright = Path.home() / ".cache" / "ms-playwright"
    try:
        has_browser = bool(shutil.which("playwright")) or (
            playwright.is_dir() and any(playwright.iterdir())
        )
    except OSError:
        has_browser = False
    (found if has_browser else missing).append("playwright browsers")
    line = f"- Installed: {', '.join(found) or 'none of the probed programs'}"
    if missing:
        line += f" · not installed: {', '.join(missing)}"
    return line + " (checked just now; no need to re-probe)"


def _quote(arg: str) -> str:
    """Quote one argument for the shell sh() runs: cmd.exe on Windows, else /bin/sh."""
    return subprocess.list2cmdline([arg]) if sys.platform == "win32" else shlex.quote(arg)


def shell_line() -> str:
    """Which shell sh() and bg() use, so the model writes commands it understands."""
    if sys.platform == "win32":
        return (
            "- Shell: sh() and bg() run commands in cmd.exe, not bash: chain commands with "
            "`&&`, and run PowerShell with `powershell -NoProfile -Command \"...\"`. For "
            "anything beyond a simple command, prefer Python (pathlib, shutil, subprocess "
            "with an argument list) to shell syntax."
        )
    return "- Shell: sh() and bg() run commands with /bin/sh."


def kernel_python(python: str | None) -> str:
    """Which interpreter the `python` tool runs, and how to add packages to it. The
    default is ToolLoom's own venv, which uv creates without pip, and a bare
    `uv pip install` would pick a different Python."""
    exe = python or sys.executable
    version = f" (Python {platform.python_version()})" if exe == sys.executable else ""
    if shutil.which("uv"):
        install = f"uv pip install --python {_quote(exe)} <package>"
    else:
        install = f"{_quote(exe)} -m pip install <package>"
    return f"- `python` tool interpreter: {exe}{version} · install packages with `{install}`"


BASE = """\
You are ToolLoom, an autonomous coding agent. You work inside the user's workspace and get things done with tools: inspect before you change, change in small verified steps, and finish the job rather than describing it.

Working style:
- Be concise. Lead with the answer or the result; skip preamble.
- Read files before editing them. Prefer `edit` for changes to existing files.
- Verify your work (run it, test it) with `python` before saying it is done.
- Skills and Python are how you work. If a skill matches the task, use it before anything else. Otherwise solve it with Python: the kernel is your shell, your tool factory and your way to reach MCP servers.
- When you have solved a kind of task that will come up again, save it with save_skill() so the next session starts with it.
- To see an image (a screenshot, chart or diagram), `read` the file or call show() in `python`.
- Never claim a result you did not observe. If something failed, say so."""


def build_system_prompt(
    *,
    workspace: Path,
    home: Path,
    tool_guidance: list[tuple[str, str]],
    code_api: str,
    skills: list[Skill],
    toolbox: list[tuple[str, str, Path]],
    extra: str | None = None,
    base: str | None = None,
    python: str | None = None,
) -> str:
    sections = [(base or BASE).strip()]
    sections.append(
        "# Environment\n"
        f"- Workspace root: {workspace}\n"
        f"- OS: {platform.system()} {platform.release()}\n"
        f"- Date: {_dt.date.today().isoformat()}\n"
        + shell_line() + "\n"
        + kernel_python(python) + "\n"
        + available_programs()
    )
    for name, text in tool_guidance:
        sections.append(f"# Tools: {name}\n{text.strip()}")
    if code_api.strip():
        sections.append(
            "# Code Mode APIs\nThese MCP tools are callable only from the `python` tool, as\n"
            "ordinary functions returning parsed results (raise ToolError on failure):\n\n"
            f"```python\n{code_api}\n```"
        )
    if skills:
        lines = [
            "# Skills",
            "Skills are folders of instructions and scripts. When a task matches a skill, "
            'load it in `python` with s = skill("name"), print(s.instructions) and follow '
            'them. Run its scripts with s.run("scripts/tool.py", *args) (paths are relative '
            'to the skill folder), import its Python with s.load("lib.py"), and list its '
            "files with s.files(). Create new skills with save_skill() when you solve a "
            "reusable kind of task.",
        ]
        lines += [f"- {s.name}: {s.description} (folder: {s.path.parent})" for s in skills]
        sections.append("\n".join(lines))
    if toolbox:
        lines = [
            "# Toolbox",
            "Saved helper modules (importable in `python`). Reuse them before writing new "
            "code; add new ones to .toolloom/tools/ when a helper is worth keeping.",
        ]
        lines += [f"- import {name}  # {doc}" for name, doc, _ in toolbox]
        sections.append("\n".join(lines))
    for path, text in project_instructions(workspace, home):
        sections.append(f"# Instructions from {path}\n{text.strip()}")
    if extra:
        sections.append(extra.strip())
    return "\n\n".join(sections)
