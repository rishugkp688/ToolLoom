"""The built-in workspace MCP server: read, write, edit, python.

It is a normal MCP server. ToolLoom connects to it over an in-memory MCP
transport, and you can also run it standalone over stdio for any other MCP
client:  ``toolloom mcp-server -C /path/to/project``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp import Image as McpImage

from ..llm.types import IMAGE_TYPES, Image
from .kernel import Kernel

MAX_LINE = 2000
BIG_FILE = 64_000_000  # read() streams files above this size instead of loading them

INSTRUCTIONS = """\
Workspace tools. Paths are relative to the workspace root unless absolute.
- read: look at files/directories (numbered lines; use offset/limit for big files).
  Reading a PNG, JPEG, GIF or WebP file shows you the image.
- write: create or overwrite a whole file. edit: exact string replacement in a file.
- python: a persistent Python kernel (state survives between calls, like a notebook
  cell; the last expression is echoed). It is your shell and your tool factory:
  * sh("cmd", timeout=60) runs a shell command, prints its output and returns a result
    (.code, .out, .ok). On timeout it kills the command and everything it started, and
    returns a failed result with the output so far.
  * bg("npm run dev", name="web") starts a long-running process; .tail(), .wait_for("ready"),
    .stop(); jobs() lists them. Use it for servers/watchers instead of blocking sh().
  * mcp.<server>.<tool>(...) calls any MCP tool listed under "Code Mode APIs" (args by
    position in signature order, or by name); chain several calls in one cell and print
    only what you need.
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
  * subprocesses, network and file access all work. Install packages with the command
    in the Environment section (it names the kernel's interpreter).\
"""


def resolve(root: Path, path: str) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (root / p)


def create_server(root: Path, kernel: Kernel | None = None) -> FastMCP:
    root = Path(root).resolve()
    owns_kernel = kernel is None  # standalone: the server manages the kernel's lifetime
    if kernel is None:  # standalone server: find skills and the toolbox like the runtime
        home = Path(os.environ.get("TOOLLOOM_HOME") or Path.home() / ".toolloom").expanduser()
        dirs = [root / ".toolloom" / "skills", root / ".claude" / "skills",
                home / "skills", Path.home() / ".claude" / "skills"]
        kernel = Kernel(
            root,
            extra_paths=[root / ".toolloom" / "tools", home / "tools"],
            env={"TOOLLOOM_HOME": str(home),
                 "TOOLLOOM_SKILL_DIRS": json.dumps([str(d) for d in dirs])},
        )

    @asynccontextmanager
    async def lifespan(_server):
        try:
            yield {}
        finally:
            if owns_kernel:
                await kernel.close()

    server = FastMCP("workspace", instructions=INSTRUCTIONS, lifespan=lifespan)
    # Held from a cell's start until its images are read: an MCP client can send calls
    # in parallel, and kernel.images belongs to whichever cell ran last.
    cell_lock = asyncio.Lock()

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
        if target.stat().st_size > BIG_FILE:  # don't load a huge log into memory
            return _read_big(target, path, offset, limit)
        data = target.read_bytes()
        if target.suffix.lower() in IMAGE_TYPES:
            # Typed by content, not extension: a provider rejects an image whose bytes
            # don't match its type, and that would break the whole conversation.
            try:
                image = Image.from_bytes(data)  # also a clear error when it's too big
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from None
            note = f"{path}: {image.media_type}, {image.size // 1024} KB"
            return [note, _mcp_image(image.media_type, image.data)]
        if b"\x00" in data[:8192]:
            return f"{path} is a binary file ({len(data)} bytes). Use python to inspect it."
        all_lines = data.decode("utf-8", "replace").splitlines()
        start = max(offset, 1)
        chunk = all_lines[start - 1 : start - 1 + max(limit, 1)]
        return _numbered(path, chunk, start, len(all_lines))

    @server.tool()
    def write(path: str, content: str) -> str:
        """Create or overwrite a file with `content`. Parent folders are created."""
        target = resolve(root, path)
        if target.is_dir():
            raise IsADirectoryError(f"{path or '.'} is a directory; give a file path")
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
        if target.is_dir():
            raise IsADirectoryError(f"{path or '.'} is a directory, not a file")
        if not target.is_file():
            raise FileNotFoundError(f"{path} does not exist")
        if not old_string:
            raise ValueError("old_string is empty; use write to create or replace a whole file")
        if old_string == new_string:
            raise ValueError("old_string and new_string are identical")
        try:
            with target.open(encoding="utf-8", newline="") as fh:
                text = fh.read()
        except UnicodeDecodeError as exc:
            # Rewriting it as UTF-8 would corrupt every other non-ASCII character in it.
            raise ValueError(
                f"{path} is not UTF-8 text (byte {exc.start}: {exc.reason}); edit only "
                "changes UTF-8 files. Use python to change it in its own encoding."
            ) from None
        # read() shows logical lines. Match those across platforms and preserve
        # every byte outside the edit, including mixed line endings.
        newline = re.compile(r"\r\n|\r|\n")
        parts = (re.escape(part) for part in newline.split(old_string))
        pattern = re.compile(r"(?:\r\n|\r|\n)".join(parts))
        first = pattern.search(text)
        if first is None:
            hint = _closest_hint(text, old_string)
            raise ValueError(f"old_string not found in {path}.{hint}")
        if not replace_all and pattern.search(text, first.end()):
            raise ValueError(
                f"old_string occurs {len(pattern.findall(text))} times in {path}; "
                "add context or set replace_all"
            )
        first_newline = newline.search(text)

        def replacement(match: re.Match) -> str:
            ending = newline.search(match[0]) or first_newline
            return re.sub(r"(?<!\r)\n", lambda _: ending[0], new_string) if ending else new_string

        starts = [m.start() for m in pattern.finditer(text)] if replace_all else [first.start()]
        updated, count = pattern.subn(replacement, text, count=0 if replace_all else 1)
        target.write_text(updated, encoding="utf-8", newline="")
        lines = [len(newline.findall(text, 0, start)) + 1 for start in starts]
        where = f"line {lines[0]}" if len(lines) == 1 else "lines " + ", ".join(
            map(str, lines[:20])) + (f" (+{len(lines) - 20} more)" if len(lines) > 20 else "")
        return f"Edited {path}: {count} replacement(s) at {where}"

    @server.tool(structured_output=False)
    async def python(code: str, timeout: float = 120) -> Any:
        """Run Python in the persistent workspace kernel and return stdout+stderr.

        Variables, imports and functions persist across calls. Use sh("...") for
        shell commands and mcp.<server>.<tool>(...) for MCP tools.
        """
        async with cell_lock:
            output, failed = await kernel.execute(code, timeout=timeout)
            images = list(kernel.images)
        if failed:
            raise RuntimeError(output.strip() or "execution failed")
        text = output if output.strip() else "(no output)"
        if images:
            return [text, *(_mcp_image(i["media_type"], i["data"]) for i in images)]
        return text

    server.kernel = kernel  # type: ignore[attr-defined]
    return server


def _numbered(path: str, chunk: list[str], start: int, total: int) -> str:
    if not total:
        return "(empty file)"
    if start > total:
        return f"{path} has only {total} lines; offset {start} is past the end."
    out = []
    for n, line in enumerate(chunk, start):
        if len(line) > MAX_LINE:
            line = line[:MAX_LINE] + f"... [{len(line) - MAX_LINE} more chars]"
        out.append(f"{n}\t{line}")
    end = start + len(chunk) - 1
    if end < total or start > 1:
        out.append(f"[lines {start}-{end} of {total}]")
    return "\n".join(out)


def _read_big(target: Path, path: str, offset: int, limit: int) -> str:
    """read() for a file too big to load: one pass, keeping only the requested lines."""
    start, stop = max(offset, 1), max(offset, 1) + max(limit, 1)
    chunk, n, at_line_start = [], 1, True
    with target.open("rb") as fh:
        if b"\x00" in fh.read(8192):
            size = target.stat().st_size
            return f"{path} is a binary file ({size} bytes). Use python to inspect it."
        fh.seek(0)
        while piece := fh.readline(1 << 20):  # bounded: a line may be gigabytes long
            if at_line_start and start <= n < stop:
                chunk.append(piece[: MAX_LINE * 2].decode("utf-8", "replace").rstrip("\r\n"))
            at_line_start = piece.endswith(b"\n")
            n += at_line_start
    return _numbered(path, chunk, start, n - 1 if at_line_start else n)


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
