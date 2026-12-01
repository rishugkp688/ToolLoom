"""Terminal interface: an interactive REPL plus one-shot `-p` mode."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
from contextlib import aclosing
from pathlib import Path

from ..config import Config
from ..core.runtime import AgentSession, Runtime
from ..core.session import SessionBusy
from ..llm.types import Image, ToolCall
from .render import describe_call, full_call, preview, sanitize

_tty = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _tty else text


DIM, BOLD, RED, GREEN, CYAN, YELLOW = "2", "1", "31", "32", "36", "33"

HELP = """\
/new                 start a new session in this folder
/sessions            list recent sessions
/resume <id>         switch to a session
/model [id]          show or set the model (backend:model for a non-default backend)
/models [backend]    list available models, by backend
/backend [name]      show the backends, or move this session to another one
/effort [level]      show or set the reasoning effort: default, low, medium, high, xhigh, max
/compact [focus]     summarise older history now
/tools               MCP servers and tools
/skills              discovered skills and saved toolbox modules
/exit                quit            (Ctrl-C stops a running turn; end a line with \\ for more)"""


def _ask(prompt: str) -> str | None:
    """Read one line from stdin, synchronously: None on EOF, KeyboardInterrupt on Ctrl-C.

    The turn is paused at an approval, so blocking the loop is fine. A reader thread
    would be left behind on Ctrl-C and swallow the next line typed at the prompt."""
    print(prompt, end="", flush=True)
    main = threading.current_thread() is threading.main_thread()
    previous = signal.getsignal(signal.SIGINT) if main else None
    if previous is not None:  # asyncio's own handler only flags it, not ending the read
        signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        line = sys.stdin.readline()
    except KeyboardInterrupt:
        print()
        raise
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)
    return line or None


class CLI:
    def __init__(
        self,
        runtime: Runtime,
        *,
        workspace: Path,
        model: str | None,
        confirm: bool,
        effort: str | None = None,
        ask=None,
    ) -> None:
        self.runtime = runtime
        self.workspace = workspace
        self.model = model
        self._pin_model = model is not None  # -m with -r: the first open overrides
        self.ask = ask or _ask  # reads an approval answer: str, or None for EOF/Ctrl-C
        self._stop = False  # Ctrl-C at an approval prompt ends the turn
        self.effort = effort  # set with -e or /effort; None keeps the session's own
        self.confirm = confirm
        self.live: AgentSession | None = None
        self.failed = False  # the last turn failed or stopped early (sets the -p exit code)

    async def approve(self, call: ToolCall) -> bool:
        if call.name == "read":
            return True
        # The whole call, not a one-line summary: what is approved is what runs.
        body = full_call(call.name, call.arguments)
        print(_c(YELLOW, f"  {call.name} wants to run:"))
        print("\n".join("  │ " + line for line in body.splitlines() or [""]))
        risky = call.name == "python"  # arbitrary code: only an explicit yes runs it
        try:
            answer = self.ask(_c(YELLOW, f"  allow {call.name}? {'[y/N]' if risky else '[Y/n]'} "))
        except KeyboardInterrupt:  # stop the turn, as Ctrl-C does elsewhere: the agent
            self._stop = True      # records the call as interrupted, turn() reports it
            raise
        if answer is None:  # EOF is not an answer
            return False
        answer = answer.strip().lower()
        return answer in ("y", "yes") or (not risky and answer == "")

    async def open(self, session_id: str | None = None) -> None:
        old = self.live
        if old and session_id == old.id:
            return
        # A resumed session keeps its own model, unless -m was given with -r.
        model = self.model if session_id is None or self._pin_model else None
        # Open first: if the id is unknown (KeyError), the current session stays usable.
        self.live = await self.runtime.open(
            session_id,
            workspace=self.workspace,
            model=model,
            approve=self.approve if self.confirm else None,
        )
        self._pin_model = False
        if session_id is not None:  # the CLI's model follows the resumed session
            self.model = self.live.agent.model
        if self.effort:  # "default" clears a resumed session's level
            self.live.set_effort(self.effort)
        if old:
            await self.runtime.close_session(old.id)
        failing = [s for s in self.live.hub.summary() if s["error"]]
        for s in failing:
            print(_c(RED, sanitize(f"MCP server {s['name']} failed: {s['error']}")))

    async def turn(self, text: str, images: list[Image] | None = None) -> str:
        assert self.live
        final, in_text, in_reason = "", False, False
        served = served_model = None  # the backend and model that answered
        self.failed = False
        try:
            async with aclosing(self.live.run(text, images)) as events:
                async for ev in events:
                    kind = ev["type"]
                    if kind == "text_delta":
                        if in_reason:
                            print()
                            in_reason = False
                        print(sanitize(ev["text"]), end="", flush=True)
                        in_text = True
                    elif kind == "reasoning_delta":
                        print(_c(DIM, sanitize(ev["text"])), end="", flush=True)
                        in_reason = True
                    elif kind == "assistant":
                        if in_text or in_reason:
                            print()
                        in_text = in_reason = False
                        final = ev["message"].get("content", "")
                        served = ev["message"].get("provider") or served
                        served_model = ev["message"].get("model") or served_model
                    elif kind == "tool_start":
                        call = describe_call(ev["name"], ev["arguments"])
                        print(_c(CYAN, f"● {sanitize(ev['name'])} ") + call)
                    elif kind == "tool_result":
                        color = RED if ev["is_error"] else DIM
                        body = preview(ev["content"], 8 if ev["is_error"] else 4)
                        if ev.get("images"):
                            body += f"\n[{len(ev['images'])} image(s) shown to the model]"
                        print(_c(color, "\n".join("  │ " + line for line in body.splitlines())))
                    elif kind == "compaction":
                        print(_c(YELLOW, "↻ context compacted"))
                    elif kind == "notice":
                        print(_c(YELLOW, f"· {sanitize(ev['text'])}"))
                    elif kind == "error":
                        print(_c(RED, f"✗ {sanitize(ev['message'])}"))
                    elif kind == "done":
                        self.failed = ev["stop_reason"] not in ("end_turn", "stop_sequence")
                        if self.failed:
                            print(_c(DIM, f"[stopped: {ev['stop_reason']}]"))
                        if served:  # stderr: keeps -p output clean for scripts
                            sys.stdout.flush()  # the reply first, then this line
                            print(_c(DIM, sanitize(f"· via {served} · {served_model}")),
                                  file=sys.stderr, flush=True)
        except SessionBusy as exc:  # another process (web UI, subagent server) runs it
            print(_c(RED, f"✗ {exc}"))
            self.failed = True
        except KeyboardInterrupt:
            if not self._stop:  # not from an approval prompt: pass it on
                raise
            print(_c(YELLOW, "[interrupted]"))
            self.failed = True
        finally:
            self._stop = False
        return final

    async def switch_backend(self, name: str) -> None:
        """No name: list the backends. With one: run this session's model on that
        backend if it lists it, else that backend's default model."""
        rt, live = self.runtime, self.live
        assert live
        gateway = rt.gateway
        current = gateway.backend(live.agent.model)
        if not name:
            for b in gateway.backends():
                marks = [m for m, on in (("in use", b["name"] == current),
                                         ("default", b["default"])) if on]
                note = _c(DIM, f"  ({', '.join(marks)})") if marks else ""
                print(f"  {b['name']:<14} {_c(DIM, b['type'])}{note}")
            print(_c(DIM, "/backend <name> switches; /models <name> lists its models"))
            return
        if name not in gateway.providers:
            names = ", ".join(b["name"] for b in gateway.backends())
            print(_c(RED, f"no backend {name!r}; configured: {names}"))
            return
        model_id = gateway.resolve(live.agent.model)[1]
        listed = {m.id.partition(":")[2] if m.provider != gateway.default_provider else m.id
                  for m in await gateway.list_models() if m.provider == name}
        spec = rt.config.providers.get(name) or {}
        if model_id not in listed and spec.get("default_model"):
            model_id = str(spec["default_model"])
        elif model_id not in listed and listed:
            print(_c(YELLOW, f"{name} doesn't list {model_id}; pick one with /models {name}"))
        target = model_id if name == gateway.default_provider else f"{name}:{model_id}"
        self.model = target
        live.set_model(target)
        print(f"backend: {name} · model: {model_id}")

    async def command(self, line: str) -> bool:
        """Handle a slash command. Returns False to exit."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        rt, live = self.runtime, self.live
        assert live
        if cmd in ("exit", "quit", "q"):
            return False
        if cmd == "help":
            print(HELP)
        elif cmd == "new":
            await self.open()
            print(_c(DIM, f"new session {self.live.id}"))
        elif cmd == "sessions":
            for meta in rt.store.list()[:20]:
                mark = "*" if meta["id"] == live.id else " "
                print(
                    f"{mark} {meta['id']}  {sanitize(meta.get('title') or '(empty)')}  "
                    + _c(DIM, meta["workspace"])
                )
        elif cmd == "resume":
            if not arg:
                print("usage: /resume <id>")
            else:
                try:
                    await self.open(arg)
                    print(_c(DIM, f"resumed {arg} ({len(self.live.session.messages)} messages)"))
                except KeyError:
                    print(_c(RED, f"no session {arg}"))
        elif cmd == "model":
            if arg:
                self.model = arg
                live.set_model(arg)
            backend = rt.gateway.backend(live.agent.model)
            print(f"model: {live.agent.model}" + _c(DIM, f"  (backend: {backend})"))
        elif cmd == "effort":
            if arg:
                try:
                    live.set_effort(arg)
                    self.effort = arg
                except ValueError as exc:
                    print(_c(RED, str(exc)))
            await rt.gateway.context_window(live.agent.model)  # loads the model list
            info = live.effort_info()
            sent = info["effective_effort"]
            note = f" (sent as {sent})" if live.agent.effort and sent != live.agent.effort else ""
            levels = ", ".join(info["efforts"]) or "none: this model has no effort setting"
            print(f"effort: {live.agent.effort or 'default'}{note}  · {live.agent.model}: {levels}")
        elif cmd == "models":
            models = await rt.gateway.list_models()
            names = [b["name"] for b in rt.gateway.backends()]
            if arg and arg not in names:
                print(_c(RED, f"no backend {arg!r}; configured: {', '.join(names)}"))
                return True
            for name in [arg] if arg else names:
                listed = [m for m in models if m.provider == name]
                print(_c(BOLD, f"{name}") + _c(DIM, f"  {len(listed)} models"))
                for m in listed:
                    window = f"  {m.context_window:,} ctx" if m.context_window else ""
                    print(f"  {sanitize(m.id)}" + _c(DIM, window))
        elif cmd == "backend":
            await self.switch_backend(arg)
        elif cmd == "compact":
            try:
                event = await live.compact(arg or None)
            except SessionBusy as exc:
                print(_c(RED, f"✗ {exc}"))
            else:
                print(_c(YELLOW, "compacted") if event else "nothing to compact")
        elif cmd == "tools":
            for s in live.hub.summary():
                error = sanitize(f"error: {s['error']}")
                state = _c(RED, error) if s["error"] else _c(DIM, s["mode"])
                print(sanitize(f"{s['name']} [") + state + sanitize(f"]: {', '.join(s['tools'])}"))
        elif cmd == "skills":
            info = live.info()
            for s in info["skills"]:
                print(sanitize(f"skill  {s['name']}: {s['description']}"))
            for t in info["toolbox"]:
                print(sanitize(f"tool   {t['name']}: {t['doc']}"))
            if not info["skills"] and not info["toolbox"]:
                print("no skills (.toolloom/skills/*/SKILL.md) or toolbox modules yet")
        else:
            print(f"unknown command /{cmd} — try /help")
        return True


def _read_input() -> str | None:
    lines = []
    prompt = _c(BOLD, "› ")
    while True:
        try:
            line = input(prompt)
        except EOFError:
            return None
        if line.endswith("\\"):
            lines.append(line[:-1])
            prompt = "  "
            continue
        lines.append(line)
        return "\n".join(lines)


def run_cli(
    config: Config,
    *,
    workspace: Path,
    model: str | None,
    prompt: str | None,
    resume: str | None,
    confirm: bool,
    images: list[Path] | None = None,
    effort: str | None = None,
) -> int:
    try:
        import readline  # noqa: F401 - line editing and history
    except ImportError:
        pass
    with asyncio.Runner() as runner:
        runtime = Runtime(config)
        cli = CLI(runtime, workspace=workspace, model=model, confirm=confirm, effort=effort)
        try:
            try:
                runner.run(cli.open(resume))
            except KeyError:
                print(_c(RED, f"no session {resume}"), file=sys.stderr)
                return 2
            if prompt is not None:
                try:
                    attached = [Image.from_file(p) for p in images or []]
                except (OSError, ValueError) as exc:
                    print(_c(RED, f"cannot attach image: {exc}"), file=sys.stderr)
                    return 2
                try:
                    runner.run(cli.turn(prompt, attached))
                except KeyboardInterrupt:
                    return 130
                return 1 if cli.failed else 0
            effort_label = f" · effort {cli.live.agent.effort}" if cli.live.agent.effort else ""
            backend = runtime.gateway.backend(cli.live.agent.model)
            print(_c(DIM, f"ToolLoom · {backend} · {cli.live.agent.model}{effort_label} · "
                          f"{workspace} · /help"))
            interrupted = False
            while True:
                try:
                    text = _read_input()
                except KeyboardInterrupt:
                    if interrupted:
                        break
                    interrupted = True
                    print(_c(DIM, "\n(Ctrl-C again or /exit to quit)"))
                    continue
                interrupted = False
                if text is None:
                    break
                text = text.strip()
                if not text:
                    continue
                try:
                    if text.startswith("/"):
                        if not runner.run(cli.command(text)):
                            break
                    else:
                        runner.run(cli.turn(text))
                except KeyboardInterrupt:
                    print(_c(YELLOW, "\n[interrupted]"))
                except Exception as exc:  # noqa: BLE001
                    print(_c(RED, sanitize(f"error: {exc}")))
        finally:
            runner.run(runtime.aclose())
    return 0
