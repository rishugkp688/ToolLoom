"""The persistent Python kernel. Runs as a child process of the host.

Protocol: newline-delimited JSON over the process's original stdin/stdout.
User code never sees those pipes: fd 0 is /dev/null and fds 1/2 point at a
per-execution capture file, so ``print`` and subprocesses are both captured.

host -> kernel  {"op": "exec", "code": str, "out": path,
                 "tools": {py_server: {py_tool: [server, tool, {py_arg: arg}, [py_arg]]}}}
kernel -> host  {"op": "call", "id": n, "server": str, "tool": str, "args": {...}}
host -> kernel  {"op": "result", "id": n, "ok": bool, "value": any, "error": str}
kernel -> host  {"op": "done", "error": bool, "images": [{"media_type", "data"}],
                 "touched": [absolute paths the cell's Python wrote, deleted or renamed]}

This file must stay standalone (stdlib only, no toolloom imports): the kernel may run
under a different interpreter than ToolLoom itself, such as a project's virtualenv.
"""

import ast
import asyncio
import base64
import builtins
import hashlib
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
_null = os.open(os.devnull, os.O_RDWR | getattr(os, "O_BINARY", 0))
os.dup2(_null, 0)
os.dup2(_null, 1)
os.dup2(_null, 2)
sys.stdin = open(os.devnull)  # noqa: SIM115
# Cell output goes to a file that the host reads back as UTF-8: write plain "\n" line
# endings (Windows text mode would turn every "\n" into "\r\n").
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(newline="\n", encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
_POSIX = os.name == "posix"
# sh() and bg() commands get their own process group, so a timeout, interrupt or
# stop() reaches everything they started (and a Ctrl-Break sent to the kernel's
# group on Windows does not reach them).
_GROUP = {"start_new_session": True} if _POSIX else {
    "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
}

_KERNEL_FILE = os.path.abspath(__file__)
_WORKSPACE = os.getcwd()
_cell_counter = 0
_tool_index: dict = {}
_loop = asyncio.new_event_loop()
_ctrl_handler = None  # Windows: the console handler that turns Ctrl-Break into SIGINT
_executing = False  # a cell is running: only then does an interrupt raise KeyboardInterrupt
_touched: set = set()  # paths the running cell's Python changed (see _audit)
_WS_PREFIX = os.path.normcase(os.path.join(_WORKSPACE, ""))
_MAX_TOUCHED = 20_000
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
# event -> the indexes of its args that name a changed path. On Windows shutil.copy2,
# copytree and move copy with _winapi.CopyFile2, which raises no "open" event.
# (os.mkdir is left out: an empty folder is not a file anyone claims.)
_PATH_EVENTS = {"os.remove": (0,), "os.rmdir": (0,), "os.rename": (0, 1),
                "shutil.rmtree": (0,), "os.truncate": (0,),
                "shutil.copyfile": (1,), "_winapi.CopyFile2": (1,)}


def _audit(event, args):
    """Record the files a cell changes from Python itself (open for writing, remove,
    rename...), so the host can tell them apart from what other processes changed in
    the same folder. Subprocesses (sh(), bg()) are not seen here."""
    if not _executing or (event != "open" and event not in _PATH_EVENTS):
        return
    try:
        if event == "open":
            path, mode, flags = args
            if mode is not None:
                if not any(c in mode for c in "wax+"):
                    return
            elif not (flags or 0) & _WRITE_FLAGS:
                return
            paths = [path]
        else:
            paths = [args[i] for i in _PATH_EVENTS[event]]
        for path in paths:
            if isinstance(path, (str, bytes, os.PathLike)) and len(_touched) < _MAX_TOUCHED:
                full = os.path.abspath(os.fsdecode(path))
                # only the workspace matters to the host (not os.devnull, temp files...)
                if os.path.normcase(full).startswith(_WS_PREFIX):
                    _touched.add(full)
    except Exception:  # noqa: BLE001 - never break user code over bookkeeping
        pass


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


_MAX_CALL_BYTES = 60_000_000  # the host reads protocol lines of up to 64 MiB


def _call_tool(server, tool, args):
    global _call_id
    _call_id += 1
    line = json.dumps({"op": "call", "id": _call_id, "server": server, "tool": tool,
                       "args": args}, default=str)
    if len(line) > _MAX_CALL_BYTES:
        raise ToolError(f"the arguments of {server}.{tool} are {len(line) / 1e6:.0f} MB; the "
                        "limit is 60 MB. Pass a file path or a smaller chunk instead.")
    _PROTO_OUT.write(line + "\n")
    _PROTO_OUT.flush()
    while True:
        msg = _recv()
        # Skip a stale answer: the host answers an interrupted call itself, and the
        # cell may have caught the KeyboardInterrupt before that answer arrived.
        if msg.get("op") == "result" and msg.get("id") == _call_id:
            break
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
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        **_GROUP,
    )
    marker = _track_group(proc, "sh")
    timed_out = False
    try:
        try:
            out, _ = _communicate(proc, timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_group(proc)
            try:
                out, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:  # something escaped the group and holds the pipe
                proc.stdout.close()
                out = b""
    except BaseException:  # KeyboardInterrupt (turn stopped) or anything else
        _kill_group(proc)
        proc.wait()
        raise
    finally:
        _untrack_group(marker)
    out = _decode(out)
    if timed_out:
        out += ("" if not out or out.endswith("\n") else "\n") + (
            f"[timed out after {timeout:g}s; the command and everything it started were killed]\n"
        )
    if not quiet and out:
        print(out, end="" if out.endswith("\n") else "\n")
    return ShellResult(proc.returncode, out)


def _decode(raw):
    """A command's output as text, with "\\n" line endings. Most tools write UTF-8 (the
    kernel's Python children do: PYTHONIOENCODING); on Windows, cmd.exe and older
    console programs write the OEM code page instead."""
    if not raw:
        return ""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8" if _POSIX else "oem", "replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")  # as text=True did


def _communicate(proc, timeout):
    """proc.communicate(), interruptible on Windows too. There a blocking wait for the
    pipe-reader threads can't be interrupted, so an interrupt would only arrive once the
    command finished; waiting in short steps lets the KeyboardInterrupt through."""
    if _POSIX:
        return proc.communicate(timeout=timeout)
    import time

    end = None if timeout is None else time.monotonic() + timeout
    while True:
        step = 0.25 if end is None else max(0.0, min(0.25, end - time.monotonic()))
        try:
            return proc.communicate(timeout=step)
        except subprocess.TimeoutExpired:
            if end is not None and time.monotonic() >= end:
                raise


def _kill_group(proc, sig=None):
    """Kill a command and everything it started (SIGKILL unless `sig` says otherwise).
    Windows has no process groups to signal: taskkill /T ends the process tree."""
    try:
        if _POSIX:
            os.killpg(proc.pid, signal.SIGKILL if sig is None else sig)
        else:
            _taskkill(proc.pid)
            if proc.poll() is None:
                proc.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _taskkill(pid):
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], stdin=subprocess.DEVNULL,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def _track_group(proc, kind):
    """Commands run in their own process group, outside the kernel's. Leave a marker
    naming the group so the host can kill it too when it kills the kernel. POSIX
    only: on Windows the host's taskkill /T on the kernel ends the command's tree, and
    killing a recorded pid later could hit an unrelated process that reused it."""
    track = os.environ.get("TOOLLOOM_KERNEL_TMP")
    if not track or not _POSIX:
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


def _untrack_finished_jobs():
    """Drop the markers of bg() jobs whose process group is gone, so a later kill
    of the kernel doesn't signal a group id the system may have reused."""
    for job in _jobs.values():
        if job._marker is None or job.alive:
            continue
        try:
            os.killpg(job.pid, 0)  # still has members (something the shell started)
        except ProcessLookupError:
            _untrack_group(job._marker)
            job._marker = None
        except OSError:  # e.g. EPERM: the group exists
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
            _kill_group(self.proc, signal.SIGTERM if _POSIX else None)
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                pass
        _kill_group(self.proc)  # children that ignored SIGTERM or outlived the shell
        self.proc.wait()
        _untrack_group(self._marker)
        self._marker = None
        return self.proc.returncode

    def __repr__(self):
        state = "running" if self.alive else f"exited {self.proc.returncode}"
        return f"<bg {self.name!r} pid={self.pid} {state} log={self.log}>"


_DEVICE_NAMES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)),
                 *(f"lpt{i}" for i in range(10))}


def _log_name(name):
    """A bg() job's log file name. The name is free text: the file must stay inside the
    folder, and two names must not share a log (a second job would truncate the first
    one's). A plain lowercase name keeps its own file name; any other gets a short hash
    of the name (Windows file names ignore case, and some are devices, such as nul)."""
    safe = re.sub(r"[^\w.-]+", "_", name).strip(".")
    if safe != name or name.lower() != name or safe.split(".")[0] in _DEVICE_NAMES:
        safe = f"{safe}-{hashlib.sha1(name.encode('utf-8', 'surrogatepass')).hexdigest()[:8]}"
    return safe + ".log"


def bg(cmd, name=None, cwd=None):
    """Start a shell command in the background and return a BgProcess (.tail(), .stop())."""
    name = str(name or f"job{len(_jobs) + 1}")
    if name in _jobs and _jobs[name].alive:
        raise ValueError(f"background job {name!r} is already running")
    folder = os.path.join(_WORKSPACE, ".toolloom", "bg")
    os.makedirs(folder, exist_ok=True)
    log = os.path.join(folder, _log_name(name))
    out = open(log, "w", encoding="utf-8")  # noqa: SIM115 - closed once the child has it
    # Its own process group, so stop() reaches what the shell started (a compound
    # command keeps the shell as parent) and an interrupt of the cell doesn't.
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, stdin=subprocess.DEVNULL,
                            stdout=out, stderr=subprocess.STDOUT, **_GROUP)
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
    if scope not in ("global", "project"):
        raise ValueError(f"scope must be 'global' or 'project', not {scope!r}")
    if scope == "project":
        root = os.path.join(_WORKSPACE, ".toolloom", "skills")
    else:
        root = os.path.join(os.environ.get("TOOLLOOM_HOME") or os.path.expanduser("~/.toolloom"),
                            "skills")
    folder = os.path.realpath(os.path.join(root, name))
    targets = []  # checked before anything is written: a bad path leaves no half skill
    for rel, content in (files or {}).items():
        target = os.path.realpath(os.path.join(folder, str(rel)))
        if not target.startswith(folder + os.sep):
            raise ValueError(f"file escapes the skill folder: {rel!r}")
        if not isinstance(content, (str, bytes, bytearray)):
            raise TypeError(f"files[{rel!r}] must be str or bytes, not {type(content).__name__}")
        targets.append((target, content))
    os.makedirs(folder, exist_ok=True)
    desc = " ".join(str(description).split())
    body = str(instructions or "").strip()
    with open(os.path.join(folder, "SKILL.md"), "w", encoding="utf-8") as fh:
        fh.write(f"---\nname: {name}\ndescription: {desc}\n---\n\n{body}\n")
    for target, content in targets:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if isinstance(content, str):
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(content)
        else:
            with open(target, "wb") as fh:
                fh.write(content)
    print(f"Saved skill {name!r} at {folder}")
    return Skill(name, desc, folder)


def _frontmatter(text):
    """name/description from a SKILL.md header (the same rules as core/prompt.py)."""
    text = text.removeprefix("\ufeff")  # Windows editors save UTF-8 with a BOM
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
                rel = os.path.relpath(os.path.join(root, n), self.path)
                out.append(rel.replace(os.sep, "/"))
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
        proc = subprocess.Popen(
            argv, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=_WORKSPACE,
            env={**os.environ, "SKILL_DIR": self.path},
            **_GROUP,  # like sh(): a timeout or interrupt ends what the script started too
        )
        marker = _track_group(proc, "sh")
        try:
            out, _ = _communicate(proc, timeout)
        except BaseException:  # a timeout (raised, as subprocess.run does) or an interrupt
            _kill_group(proc)
            proc.wait()
            raise
        finally:
            _untrack_group(marker)
        out = _decode(out)
        if not quiet and out:
            print(out, end="" if out.endswith("\n") else "\n")
        return ShellResult(proc.returncode, out)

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
            try:
                with open(skill_md, encoding="utf-8", errors="replace") as fh:
                    meta = _frontmatter(fh.read())[0]
            except OSError:  # missing, a folder named SKILL.md, unreadable
                continue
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


def _add_image(label, raw=None, data=None):
    if raw is None:
        try:
            if isinstance(data, str):
                data = data.encode("ascii")  # non-ASCII: a ValueError, reported below
            if not isinstance(data, (bytes, bytearray)):
                raise TypeError(f"expected str or bytes, not {type(data).__name__}")
            # line-wrapped base64 (base64.encodebytes, MIME) is still valid base64
            raw = base64.b64decode(b"".join(data.split()), validate=True)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"show(): the image data is not valid base64 ({exc})") from None
    # Trust the content, not the label (a file extension, a media_type field): a
    # provider rejects an image whose bytes don't match its type, and that breaks the
    # whole conversation, not just this cell.
    media_type = _sniff(raw)
    if media_type is None:
        raise ValueError(f"show() takes PNG, JPEG, GIF or WebP images; {label} is not one")
    size = len(raw)
    if size > _MAX_IMAGE_BYTES:
        raise ValueError(f"image is {size / 1e6:.1f} MB; the limit is 3.75 MB. Downscale it "
                         "first, e.g. PIL.Image.open(p).thumbnail((1600, 1600)).")
    if len(_shown) >= _MAX_IMAGES_PER_CELL:
        raise ValueError(f"show() takes at most {_MAX_IMAGES_PER_CELL} images per cell")
    data = base64.b64encode(raw).decode("ascii")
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
            _add_image(f"the {obj['media_type']} data", data=obj["data"])
        elif isinstance(obj, (str, os.PathLike)):
            ext = os.path.splitext(str(obj))[1].lower()
            if ext not in _IMAGE_TYPES:
                raise ValueError(f"{obj} is not a PNG, JPEG, GIF or WebP file")
            with open(obj, "rb") as fh:
                _add_image(str(obj), raw=fh.read())
        elif isinstance(obj, (bytes, bytearray)):
            _add_image("the data", raw=bytes(obj))
        elif hasattr(obj, "savefig"):
            buf = io.BytesIO()
            obj.savefig(buf, format="png", bbox_inches="tight")
            _add_image("the figure", raw=buf.getvalue())
        elif hasattr(obj, "save") and hasattr(obj, "mode"):
            buf = io.BytesIO()
            (obj if obj.mode in ("RGB", "RGBA", "L", "P") else obj.convert("RGBA")).save(
                buf, format="PNG")
            _add_image("the image", raw=buf.getvalue())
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
    # A cell that rebinds __builtins__ would otherwise break every later cell.
    _namespace["__builtins__"] = builtins
    tree = compile(code, filename, "exec", ast.PyCF_ONLY_AST)  # no ast.py frame on errors
    last = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    result = eval(compile(tree, filename, "exec", flags=flags), _namespace)
    if inspect.iscoroutine(result):
        _run_coroutine(result)
    if last is not None:
        value = eval(compile(last, filename, "eval", flags=flags), _namespace)
        if inspect.iscoroutine(value):
            value = _run_coroutine(value)
        if value is not None:
            print(repr(value))


def _run_coroutine(coro):
    """Run a top-level await. On an interrupt, cancel it, so it doesn't resume in a
    later cell's await."""
    task = _loop.create_task(coro)
    try:
        return _loop.run_until_complete(task)
    except BaseException:
        if not task.done():
            task.cancel()
            try:
                _loop.run_until_complete(asyncio.wait([task], timeout=1))
            except BaseException:  # noqa: BLE001 - the first error is the one to report
                pass
        raise


def _format_error(exc):
    """The traceback without the kernel's own frames (the cell runner, the helpers'
    internals, the interrupt handler): the model needs its code's frames and the error."""
    report = traceback.TracebackException.from_exception(exc)
    pending, seen = [report], set()
    while pending:
        te = pending.pop()
        if id(te) in seen:
            continue
        seen.add(id(te))
        te.stack = traceback.StackSummary.from_list(
            [f for f in te.stack if os.path.abspath(f.filename) != _KERNEL_FILE])
        pending += [c for c in (te.__cause__, te.__context__) if c is not None]
        pending += getattr(te, "exceptions", None) or []
    return "".join(report.format())


def _execute(msg):
    global _tool_index, _executing
    _untrack_finished_jobs()
    _tool_index = msg.get("tools") or {}
    _shown.clear()
    _touched.clear()
    _restore_streams()
    # O_BINARY: on Windows a text-mode descriptor turns each "\n" into "\r\n" on write
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    fd = os.open(msg["out"], flags, 0o600)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)
    failed = False
    try:
        try:
            _executing = True
            _run_cell(msg["code"])
        finally:
            _executing = False  # a late interrupt from here on is ignored
    except SystemExit as exc:
        _restore_streams()
        print(f"SystemExit: {exc.code}")
    except BaseException as exc:  # noqa: BLE001 - report everything to the model
        failed = True
        _restore_streams()
        sys.stderr.write(_format_error(exc))
    finally:
        _restore_streams()
        os.dup2(_null, 1)
        os.dup2(_null, 2)
    return failed


_STREAMS = [sys.stdout, sys.stderr]


def _restore_streams():
    """Flush the cell's output. A cell may have set sys.stdout/stderr to None or closed
    them: put working streams back, or the kernel itself would crash on them."""
    for fd, name in ((1, "stdout"), (2, "stderr")):
        stream = getattr(sys, name)
        try:
            stream.flush()
            if not stream.closed:
                continue
        except Exception:  # noqa: BLE001 - None, closed, or a broken replacement
            pass
        if _STREAMS[fd - 1].closed:
            _STREAMS[fd - 1] = io.TextIOWrapper(
                io.FileIO(fd, "w", closefd=False), encoding="utf-8", errors="replace",
                newline="\n", write_through=True)
        setattr(sys, name, _STREAMS[fd - 1])


def _windows_interrupts():
    """Windows has no SIGINT to send to one process: the host sends Ctrl-Break to the
    kernel's process group instead, and this turns it into a real SIGINT, so the cell
    gets a KeyboardInterrupt even inside time.sleep() or an asyncio wait."""
    try:
        import ctypes
        from ctypes import wintypes

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
        def on_ctrl(event):
            if event == 1:  # CTRL_BREAK_EVENT
                signal.raise_signal(signal.SIGINT)
                try:  # wake a top-level await, so the handler runs (Windows only)
                    _loop.call_soon_threadsafe(lambda: None)
                except RuntimeError:  # the loop is closed
                    pass
                return True
            return False

        if ctypes.windll.kernel32.SetConsoleCtrlHandler(on_ctrl, True):
            return on_ctrl  # keep a reference: the callback must outlive this frame
    except (ImportError, AttributeError, OSError):
        pass
    return None


def _on_interrupt(signum, frame):
    """An interrupt stops the running cell. One that arrives after the cell finished
    (the host's stop raced its end) is ignored: raised between cells it would kill
    the kernel, or break the next cell."""
    if _executing:
        raise KeyboardInterrupt


def main():
    global _ctrl_handler
    signal.signal(signal.SIGINT, _on_interrupt)
    if not _POSIX:
        _ctrl_handler = _windows_interrupts()
    for path in reversed(json.loads(os.environ.get("TOOLLOOM_PYTHONPATH", "[]"))):
        if path not in sys.path:
            sys.path.insert(0, path)
    sys.path.insert(0, os.getcwd())
    _namespace["ROOT"] = _WORKSPACE
    sys.addaudithook(_audit)
    _send({"op": "ready", "pid": os.getpid()})
    while True:
        msg = _recv()
        if msg.get("op") == "exec":
            failed = _execute(msg)
            _send({"op": "done", "error": failed, "images": list(_shown),
                   "touched": sorted(_touched)})


if __name__ == "__main__":
    main()
