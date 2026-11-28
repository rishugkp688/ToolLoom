"""The built-in workspace MCP server: read, write, edit, python.

It is a normal MCP server. ToolLoom connects to it over an in-memory MCP
transport, and you can also run it standalone over stdio for any other MCP
client:  ``toolloom mcp-server -C /path/to/project``.
"""

from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp import Image as McpImage

from ..llm.types import IMAGE_TYPES, Image
from .kernel import Kernel

MAX_LINE = 2000

INSTRUCTIONS = """\
Workspace tools. Paths are relative to the workspace root unless absolute.
- read: look at files/directories (numbered lines; use offset/limit for big files).
  Reading a PNG, JPEG, GIF or WebP file shows you the image.
- write: create or overwrite a whole file. edit: exact string replacement in a file.
- python: a persistent Python kernel (state survives between calls, like a notebook
  cell; the last expression is echoed). It is your shell and your tool factory:
  * sh("cmd") runs a shell command, prints its output and returns a result (.code, .out).
  * bg("npm run dev", name="web") starts a long-running process; .tail(), .wait_for("ready"),
    .stop(); jobs() lists them. Use it for servers/watchers instead of blocking sh().
  * mcp.<server>.<tool>(**kwargs) calls any MCP tool listed under "Code Mode APIs";
    chain several calls in one cell and print only what you need.
  * skills() lists skills; skill("name") gives .instructions, .files(), .read(path),
    .run("scripts/x.py", *args) and .load("lib.py") to import a skill's Python.
  * show(x) shows you images with the cell's output: a file path, bytes, a PIL image,
    a matplotlib figure, or an MCP result carrying images. Use it to look at
    screenshots, charts and diagrams you produce.
  * Define helpers on the fly and reuse them in later calls. To keep a helper for
    future sessions, save it as a module in .toolloom/tools/<name>.py with a
    docstring; that folder is importable.
  * save_skill(name, description, instructions, files={...}, scope="global"|"project")
    creates a reusable skill (SKILL.md + scripts) available to every future session.
  * subprocesses, pip installs, network and file access all work.\
"""


def resolve(root: Path, path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (root / p)


def create_server(root: Path, kernel: Kernel | None = None) -> FastMCP:
    root = Path(root).resolve()
    owns_kernel = kernel is None  # standalone: the server manages the kernel's lifetime
    if kernel is None:  # standalone server: discover skills the way the runtime does
        dirs = [root / ".toolloom" / "skills", root / ".claude" / "skills",
                Path.home() / ".toolloom" / "skills", Path.home() / ".claude" / "skills"]
        kernel = Kernel(root, env={"TOOLLOOM_SKILL_DIRS": json.dumps([str(d) for d in dirs])})

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {}
        finally:
            if owns_kernel:
                await kernel.close()

    server = FastMCP("workspace", instructions=INSTRUCTIONS, lifespan=lifespan)

    @server.tool(structured_output=False)
    def read(path: str, offset: int = 1, limit: int = 2000) -> Any:
        """Read a text file and return it with line numbers (`N<TAB>line`).

        offset is the 1-based first line, limit the number of lines. Reading a
        directory lists its entries. Reading a PNG, JPEG, GIF or WebP file returns
        the image itself, so you can see it.
        """
        target = resolve(root, path)
        if target.is_dir():
            entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            lines = [f"{e.name}/" if e.is_dir() else e.name for e in entries[:1000]]
            if len(entries) > 1000:
                lines.append(f"... {len(entries) - 1000} more")
            return "\n".join(lines) or "(empty directory)"
        if not target.exists():
            raise FileNotFoundError(f"{path} does not exist")
        if target.suffix.lower() in IMAGE_TYPES:
            image = Image.from_file(target)  # raises a clear error when it's too big
            note = f"{path}: {image.media_type}, {image.size // 1024} KB"
            return [note, _mcp_image(image.media_type, image.data)]
        data = target.read_bytes()
        if b"\x00" in data[:8192]:
            return f"{path} is a binary file ({len(data)} bytes). Use python to inspect it."
        all_lines = data.decode("utf-8", "replace").splitlines()
        start = max(offset, 1)
        chunk = all_lines[start - 1 : start - 1 + max(limit, 1)]
        out = []
        for n, line in enumerate(chunk, start):
            if len(line) > MAX_LINE:
                line = line[:MAX_LINE] + f"... [{len(line) - MAX_LINE} more chars]"
            out.append(f"{n}\t{line}")
        end = start + len(chunk) - 1
        if not all_lines:
            return "(empty file)"
        if end < len(all_lines) or start > 1:
            out.append(f"[lines {start}-{end} of {len(all_lines)}]")
        return "\n".join(out)

    @server.tool()
    def write(path: str, content: str) -> str:
        """Create or overwrite a file with `content`. Parent folders are created."""
        target = resolve(root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        target.write_text(content, encoding="utf-8", newline="")
        lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
        return f"{'Overwrote' if existed else 'Created'} {path} ({lines} lines)"

    @server.tool()
    def edit(path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        """Replace exact text in a file.

        `old_string` must match exactly (including indentation) and be unique
        unless replace_all is true. Include enough surrounding context.
        """
        target = resolve(root, path)
        if not target.is_file():
            raise FileNotFoundError(f"{path} does not exist")
        if old_string == new_string:
            raise ValueError("old_string and new_string are identical")
        text = target.read_text(encoding="utf-8")
        count = text.count(old_string)
        if count == 0:
            hint = _closest_hint(text, old_string)
            raise ValueError(f"old_string not found in {path}.{hint}")
        if count > 1 and not replace_all:
            raise ValueError(
                f"old_string occurs {count} times in {path}; add context or set replace_all"
            )
        updated = (
            text.replace(old_string, new_string)
            if replace_all
            else text.replace(old_string, new_string, 1)
        )
        target.write_text(updated, encoding="utf-8", newline="")
        line = text[: text.index(old_string)].count("\n") + 1
        return f"Edited {path}: {count if replace_all else 1} replacement(s) at line {line}"

    @server.tool(structured_output=False)
    async def python(code: str, timeout: float = 120) -> Any:
        """Run Python in the persistent workspace kernel and return stdout+stderr.

        Variables, imports and functions persist across calls. Use sh("...") for
        shell commands and mcp.<server>.<tool>(...) for MCP tools.
        """
        output, failed = await kernel.execute(code, timeout=timeout)
        if failed:
            raise RuntimeError(output.strip() or "execution failed")
        text = output if output.strip() else "(no output)"
        if kernel.images:
            return [text, *(_mcp_image(i["media_type"], i["data"]) for i in kernel.images)]
        return text

    server.kernel = kernel  # type: ignore[attr-defined]
    return server


def _mcp_image(media_type: str, data: str) -> McpImage:
    return McpImage(data=base64.b64decode(data), format=media_type.split("/", 1)[1])


def _closest_hint(text: str, needle: str) -> str:
    first = needle.strip().splitlines()[0].strip() if needle.strip() else ""
    if first and first in text:
        line = text[: text.index(first)].count("\n") + 1
        return (
            f" The first line appears near line {line}; whitespace or later lines differ."
            " Re-read the file and copy the text exactly."
        )
    return " Re-read the file and copy the text exactly."
