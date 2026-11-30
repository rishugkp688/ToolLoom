"""The persistent Python kernel. Runs as a child process of the host.

Protocol: newline-delimited JSON over the process's original stdin/stdout.
User code never sees those pipes: fd 0 is /dev/null and fds 1/2 point at a
per-execution capture file, so ``print`` and subprocesses are both captured.

host -> kernel  {"op": "exec", "code": str, "out": path,
                 "tools": {py_server: {py_tool: [server, tool, {py_arg: arg}, [py_arg]]}}}
kernel -> host  {"op": "call", "id": n, "server": str, "tool": str, "args": {...}}
host -> kernel  {"op": "result", "id": n, "ok": bool, "value": any, "error": str}
kernel -> host  {"op": "done", "error": bool, "images": [{"media_type", "data"}]}

This file must stay standalone (stdlib only, no toolloom imports): the kernel may run
under a different interpreter than ToolLoom itself, such as a project's virtualenv.
"""

import ast
import asyncio
import base64
import importlib.util
import inspect
import io
import json
import linecache
import os
import re
import signal
import subprocess
import sys
import traceback

_PROTO_IN = os.fdopen(os.dup(0), "r", encoding="utf-8")
_PROTO_OUT = os.fdopen(os.dup(1), "w", encoding="utf-8")
_null = os.open(os.devnull, os.O_RDWR)
os.dup2(_null, 0)
os.dup2(_null, 1)
os.dup2(_null, 2)
sys.stdin = open(os.devnull)  # noqa: SIM115

_KERNEL_FILE = os.path.abspath(__file__)
_WORKSPACE = os.getcwd()
_cell_counter = 0
_tool_index: dict = {}
_loop = asyncio.new_event_loop()


def _send(obj):
    _PROTO_OUT.write(json.dumps(obj, default=str) + "\n")
    _PROTO_OUT.flush()


def _recv():
    line = _PROTO_IN.readline()
    if not line:
        os._exit(0)
    return json.loads(line)


# --- Code Mode: MCP tools as Python functions --------------------------------------


class ToolError(Exception):
    """Raised when an MCP tool call fails."""


_call_id = 0


def _call_tool(server, tool, args):
    global _call_id
    _call_id += 1
    _send({"op": "call", "id": _call_id, "server": server, "tool": tool, "args": args})
    msg = _recv()
    if not msg.get("ok"):
        raise ToolError(msg.get("error") or "tool call failed")
    return msg.get("value")


class _Server:
    def __init__(self, py_name):
        self._py_name = py_name

    def _tools(self):
        return _tool_index.get(self._py_name, {})

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        target = self._tools().get(name)
        if target is None:
            raise AttributeError(
                f"MCP server {self._py_name!r} has no tool {name!r}. "
                f"Available: {sorted(self._tools())}"
            )
        server, tool, *rest = target
        renames = rest[0] if rest else {}  # e.g. max_results -> "max-results"
        params = rest[1] if len(rest) > 1 else []  # signature order, for positional args
        label = f"mcp.{self._py_name}.{name}()"

        def invoke(*args, **kwargs):
            if len(args) > len(params):
                raise TypeError(
                    f"{label} takes {len(params)} positional argument(s) but {len(args)} "
                    f"were given; parameters in order: {params}. Pass extras by name."
                )
            for key, value in zip(params, args, strict=False):
                if key in kwargs:
                    raise TypeError(f"{label} got multiple values for argument {key!r}")
                kwargs[key] = value
            return _call_tool(server, tool, {renames.get(k, k): v for k, v in kwargs.items()})

        invoke.__name__ = name
        return invoke

    def __dir__(self):
        return sorted(self._tools())

    def __repr__(self):
        return f"<mcp server {self._py_name}: {', '.join(sorted(self._tools()))}>"


class _MCP:
    """``mcp.<server>.<tool>(...)`` calls an MCP tool and returns its result.

    Arguments go by position (in the documented signature order) or by name."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in _tool_index:
            raise AttributeError(f"no MCP server {name!r}. Available: {sorted(_tool_index)}")
        return _Server(name)

    def __dir__(self):
        return sorted(_tool_index)

    def __repr__(self):
        return f"<mcp servers: {', '.join(sorted(_tool_index)) or 'none'}>"


# --- shell helper -----------------------------------------------------------------


class ShellResult:
    def __init__(self, code, out):
        self.code = code
        self.out = out
        self.ok = code == 0

    def __repr__(self):
        return f"<exit {self.code}>"

    def __str__(self):
        return self.out


def sh(cmd, timeout=None, quiet=False, cwd=None):
    """Run a shell command; print its combined output and return a ShellResult.

    The command runs in its own process group, so a timeout or an interrupt stops
    everything it started, not just the shell. A timeout returns a failed result with
    the output so far instead of raising."""
    posix = os.name == "posix"
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        text=True,
        errors="replace",
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=posix,
    )
    marker = _track_group(proc, "sh")
    timed_out = False
    try:
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            try:
                out, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:  # something escaped the group and holds the pipe
                proc.stdout.close()
                out = ""
    except BaseException:  # KeyboardInterrupt (turn stopped) or anything else
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        _untrack_group(marker)
    out = out or ""
    if timed_out:
        out += ("" if not out or out.endswith("\n") else "\n") + (
            f"[timed out after {timeout:g}s; the command and everything it started were killed]\n"
        )
    if not quiet and out:
        print(out, end="" if out.endswith("\n") else "\n")
    return ShellResult(proc.returncode, out)


def _kill_group(proc, sig=signal.SIGKILL):
    try:
        if os.name == "posix":
            os.killpg(proc.pid, sig)
        else:
            proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _track_group(proc, kind):
    """Commands run in their own process group, outside the kernel's. Leave a marker
    naming the group so the host can kill it too when it kills the kernel."""
    track = os.environ.get("TOOLLOOM_KERNEL_TMP")
    if os.name != "posix" or not track:
        return None
    marker = os.path.join(track, f"{kind}-{proc.pid}.pgid")
    try:
        with open(marker, "w") as f:
            f.write(str(proc.pid))
    except OSError:
        return None
    return marker


def _untrack_group(marker):
    if marker:
        try:
            os.unlink(marker)
        except OSError:
            pass


# --- background processes -------------------------------------------------------------

_jobs = {}


class BgProcess:
    """A long-running command (dev server, watcher…). Output goes to a log file."""

    def __init__(self, name, cmd, proc, log, marker=None):
        self.name, self.cmd, self.proc, self.log = name, cmd, proc, log
        self._marker = marker

    @property
    def alive(self):
        return self.proc.poll() is None

    @property
    def pid(self):
        return self.proc.pid

    def tail(self, n=40):
        """Return the last n lines of output."""
        try:
            with open(self.log, encoding="utf-8", errors="replace") as fh:
                return "".join(fh.readlines()[-n:])
        except OSError:
            return ""

    def wait_for(self, text, timeout=30):
        """Block until `text` appears in the output (e.g. 'Listening on'). Returns True/False."""
        import time

        end = time.time() + timeout
        while time.time() < end:
            if text in self.tail(500):
                return True
            if not self.alive:
                return False
            time.sleep(0.25)
        return False

    def stop(self):
        """Stop the command and everything it started (its whole process group)."""
        if self.alive:
            _kill_group(self.proc, signal.SIGTERM)
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        _kill_group(self.proc)  # children that ignored SIGTERM or outlived the shell
        self.proc.wait()
        _untrack_group(self._marker)
        return self.proc.returncode

    def __repr__(self):
        state = "running" if self.alive else f"exited {self.proc.returncode}"
        return f"<bg {self.name!r} pid={self.pid} {state} log={self.log}>"


def bg(cmd, name=None, cwd=None):
    """Start a shell command in the background and return a BgProcess (.tail(), .stop())."""
    name = name or f"job{len(_jobs) + 1}"
    if name in _jobs and _jobs[name].alive:
        raise ValueError(f"background job {name!r} is already running")
    folder = os.path.join(_WORKSPACE, ".toolloom", "bg")
    os.makedirs(folder, exist_ok=True)
    log = os.path.join(folder, f"{name}.log")
    out = open(log, "w", encoding="utf-8")  # noqa: SIM115 - closed once the child has it
    # Its own process group, so stop() reaches what the shell started (a compound
    # command keeps the shell as parent) and an interrupt of the cell doesn't.
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=os.name == "posix")
    out.close()  # the child has its own copy
    _jobs[name] = BgProcess(name, cmd, proc, log, _track_group(proc, "bg"))
    return _jobs[name]


def jobs():
    """All background jobs started in this kernel."""
    return dict(_jobs)


# --- skills -----------------------------------------------------------------------------


def save_skill(name, description, instructions, files=None, scope="global"):
    """Create or update a skill so every future session can use it.

    name: lowercase-dashed id; description: when to use it (shown to the agent);
    instructions: the SKILL.md body; files: {"scripts/run.py": "..."} extra files;
    scope: "global" (~/.toolloom/skills) or "project" (<workspace>/.toolloom/skills).
    """
    import re

    if not re.match(r"^[a-z0-9][a-z0-9-]{0,63}$", name):
        raise ValueError("skill name must be lowercase letters, digits and dashes")
    if not str(description).strip():
        raise ValueError("description is required")
    if scope == "project":
        root = os.path.join(_WORKSPACE, ".toolloom", "skills")
    else:
        root = os.path.join(os.environ.get("TOOLLOOM_HOME") or os.path.expanduser("~/.toolloom"),
                            "skills")
    folder = os.path.realpath(os.path.join(root, name))
    os.makedirs(folder, exist_ok=True)
    desc = " ".join(str(description).split())
    with open(os.path.join(folder, "SKILL.md"), "w", encoding="utf-8") as fh:
        fh.write(f"---\nname: {name}\ndescription: {desc}\n---\n\n{instructions.strip()}\n")
    for rel, content in (files or {}).items():
        target = os.path.realpath(os.path.join(folder, rel))
        if not target.startswith(folder + os.sep):
            raise ValueError(f"file escapes the skill folder: {rel}")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
    print(f"Saved skill {name!r} at {folder}")
    return Skill(name, desc, folder)


def _frontmatter(text):
    """name/description from a SKILL.md header (the same rules as core/prompt.py)."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not match:
        return {}, text
    meta, key = {}, None
    for line in match.group(1).splitlines():
        kv = re.match(r"^([A-Za-z_][\w-]*):\s*(.*)$", line)
        if kv:
            key, value = kv.group(1), kv.group(2).strip()
            meta[key] = value.strip("\"'") if value not in ("|", ">", ">-", "|-") else ""
        elif key and line.startswith((" ", "\t")):
            meta[key] = (meta[key] + " " + line.strip()).strip()
    return meta, text[match.end():]


class Skill:
    """A skill: a folder with SKILL.md (instructions) plus scripts and resources."""

    def __init__(self, name, description, path):
        self.name, self.description, self.path = name, description, os.path.realpath(path)

    @property
    def instructions(self):
        """The SKILL.md body: what to do, without the header."""
        return _frontmatter(self.read("SKILL.md"))[1].strip()

    def files(self):
        """Every file in the skill, as paths relative to its folder."""
        out = []
        for root, dirs, names in os.walk(self.path):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
            for n in sorted(names):
                out.append(os.path.relpath(os.path.join(root, n), self.path))
        return out

    def _inside(self, rel):
        target = os.path.realpath(os.path.join(self.path, rel))
        if target != self.path and not target.startswith(self.path + os.sep):
            raise ValueError(f"{rel} is outside the skill folder")
        if not os.path.isfile(target):
            raise FileNotFoundError(f"skill {self.name!r} has no file {rel!r}")
        return target

    def read(self, rel):
        """The text of one of the skill's files."""
        with open(self._inside(rel), encoding="utf-8", errors="replace") as fh:
            return fh.read()

    def run(self, script, *args, timeout=None, quiet=False):
        """Run one of the skill's scripts in the workspace; print and return its output.

        .py runs with this kernel's Python, .sh with bash, .js with node; anything else
        is executed directly. Arguments are passed as-is, never through a shell, and
        the script gets SKILL_DIR in its environment.
        """
        target = self._inside(script)
        runner = {".py": [sys.executable], ".sh": ["bash"], ".js": ["node"]}
        argv = runner.get(os.path.splitext(target)[1], []) + [target, *map(str, args)]
        proc = subprocess.run(
            argv, timeout=timeout, text=True, errors="replace", stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=_WORKSPACE,
            env={**os.environ, "SKILL_DIR": self.path},
        )
        if not quiet and proc.stdout:
            print(proc.stdout, end="" if proc.stdout.endswith("\n") else "\n")
        return ShellResult(proc.returncode, proc.stdout)

    def load(self, module):
        """Import one of the skill's Python files into this kernel and return the module."""
        target = self._inside(module)
        stem = re.sub(r"\W", "_", os.path.splitext(os.path.basename(target))[0])
        name = "skill_" + re.sub(r"\W", "_", self.name) + "_" + stem
        spec = importlib.util.spec_from_file_location(name, target)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    def __repr__(self):
        return f"<skill {self.name}: {self.description}>"


def skills():
    """Every skill available here, highest priority first (project before global)."""
    found = {}
    for root in json.loads(os.environ.get("TOOLLOOM_SKILL_DIRS", "[]")):
        try:
            entries = sorted(os.listdir(root))
        except OSError:
            continue
        for entry in entries:
            skill_md = os.path.join(root, entry, "SKILL.md")
            if not os.path.isfile(skill_md):
                continue
            with open(skill_md, encoding="utf-8", errors="replace") as fh:
                meta = _frontmatter(fh.read())[0]
            name = meta.get("name") or entry
            if name not in found:
                found[name] = Skill(name, meta.get("description", ""), os.path.dirname(skill_md))
    return list(found.values())


def skill(name):
    """Look up a skill by name: skill("pdf").instructions, .run("scripts/x.py", ...)."""
    for item in skills():
        if item.name == name:
            return item
    raise KeyError(f"no skill {name!r}. Available: {[s.name for s in skills()]}")


# --- images -----------------------------------------------------------------------------

_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".gif": "image/gif", ".webp": "image/webp"}
_MAX_IMAGE_BYTES = 3_750_000
_MAX_IMAGES_PER_CELL = 8
_shown = []


def _sniff(raw):
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _add_image(media_type, raw=None, data=None):
    if media_type not in _IMAGE_TYPES.values():
        raise ValueError("show() takes PNG, JPEG, GIF or WebP images")
    size = len(raw) if raw is not None else len(data) * 3 // 4
    if size > _MAX_IMAGE_BYTES:
        raise ValueError(f"image is {size / 1e6:.1f} MB; the limit is 3.75 MB. Downscale it "
                         "first, e.g. PIL.Image.open(p).thumbnail((1600, 1600)).")
    if len(_shown) >= _MAX_IMAGES_PER_CELL:
        raise ValueError(f"show() takes at most {_MAX_IMAGES_PER_CELL} images per cell")
    data = data or base64.b64encode(raw).decode("ascii")
    _shown.append({"media_type": media_type, "data": data})
    print(f"[image {len(_shown)} shown to the model: {media_type}, {size // 1024} KB]")


def show(*items):
    """Show images to the model along with this cell's output.

    Each item can be a file path, raw PNG/JPEG/GIF/WebP bytes, a PIL image, a
    matplotlib figure (or pyplot itself), or an MCP result that carries images.
    """
    for obj in items:
        if isinstance(obj, (list, tuple)):
            show(*obj)
        elif isinstance(obj, dict) and "images" in obj:
            show(*obj["images"])
        elif isinstance(obj, dict) and "media_type" in obj and "data" in obj:
            _add_image(obj["media_type"], data=obj["data"])
        elif isinstance(obj, (str, os.PathLike)):
            ext = os.path.splitext(str(obj))[1].lower()
            if ext not in _IMAGE_TYPES:
                raise ValueError(f"{obj} is not a PNG, JPEG, GIF or WebP file")
            with open(obj, "rb") as fh:
                _add_image(_IMAGE_TYPES[ext], raw=fh.read())
        elif isinstance(obj, (bytes, bytearray)):
            _add_image(_sniff(bytes(obj)), raw=bytes(obj))
        elif hasattr(obj, "savefig"):
            buf = io.BytesIO()
            obj.savefig(buf, format="png", bbox_inches="tight")
            _add_image("image/png", raw=buf.getvalue())
        elif hasattr(obj, "save") and hasattr(obj, "mode"):
            buf = io.BytesIO()
            (obj if obj.mode in ("RGB", "RGBA", "L", "P") else obj.convert("RGBA")).save(
                buf, format="PNG")
            _add_image("image/png", raw=buf.getvalue())
        else:
            raise TypeError(f"show() can't display a {type(obj).__name__}")


# --- execution ------------------------------------------------------------------------

_namespace = {
    "__name__": "__main__",
    "__builtins__": __builtins__,
    "mcp": _MCP(),
    "sh": sh,
    "bg": bg,
    "jobs": jobs,
    "save_skill": save_skill,
    "skills": skills,
    "skill": skill,
    "show": show,
    "ToolError": ToolError,
}


def _run_cell(code):
    global _cell_counter
    # The workspace can acquire its first toolbox directory between cells.
    # Python otherwise remembers that a sys.path entry didn't exist.
    importlib.invalidate_caches()
    _cell_counter += 1
    filename = f"<cell {_cell_counter}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    tree = ast.parse(code, filename, "exec")
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    result = eval(compile(tree, filename, "exec", flags=flags), _namespace)
    if inspect.iscoroutine(result):
        _loop.run_until_complete(result)
    if last is not None:
        value = eval(compile(last, filename, "eval", flags=flags), _namespace)
        if inspect.iscoroutine(value):
            value = _loop.run_until_complete(value)
        if value is not None:
            print(repr(value))


def _format_error(exc):
    tb = exc.__traceback__
    while tb is not None and os.path.abspath(tb.tb_frame.f_code.co_filename) == _KERNEL_FILE:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(exc), exc, tb))


def _execute(msg):
    global _tool_index
    _tool_index = msg.get("tools") or {}
    _shown.clear()
    sys.stdout.flush()
    sys.stderr.flush()
    fd = os.open(msg["out"], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    failed = False
    try:
        _run_cell(msg["code"])
    except SystemExit as exc:
        print(f"SystemExit: {exc.code}")
    except BaseException as exc:  # noqa: BLE001 - report everything to the model
        failed = True
        sys.stdout.flush()
        sys.stderr.write(_format_error(exc))
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(_null, 1)
        os.dup2(_null, 2)
    return failed


def main():
    for path in reversed(json.loads(os.environ.get("TOOLLOOM_PYTHONPATH", "[]"))):
        if path not in sys.path:
            sys.path.insert(0, path)
    sys.path.insert(0, os.getcwd())
    _namespace["ROOT"] = _WORKSPACE
    _send({"op": "ready", "pid": os.getpid()})
    while True:
        msg = _recv()
        if msg.get("op") == "exec":
            failed = _execute(msg)
            _send({"op": "done", "error": failed, "images": list(_shown)})


if __name__ == "__main__":
    main()
