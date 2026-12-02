"""ToolLoom entry point.

toolloom                       interactive terminal session in the current folder
toolloom -p "fix the tests"    one-shot
toolloom web                   web UI on http://127.0.0.1:8000
toolloom mcp-server            serve the workspace tools over stdio to any MCP client
toolloom agent-server          serve a ToolLoom subagent over stdio (delegate, transcript)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .llm.types import EFFORTS


def _utf8_output() -> None:
    """Windows gives piped or redirected output the ANSI code page (cp1252), which
    can't encode the symbols the CLI prints (or most model replies): write UTF-8 there,
    and never fail on a character the console can't show."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if encoding == "utf8":
            continue
        try:
            if stream.isatty():
                stream.reconfigure(errors="replace")  # type: ignore[union-attr]
            else:
                stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _utf8_output()
    parser = argparse.ArgumentParser(
        prog="toolloom", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "command", nargs="?", default="chat", choices=["chat", "web", "mcp-server", "agent-server"]
    )
    parser.add_argument("-p", "--prompt", help="run one prompt non-interactively and exit")
    parser.add_argument(
        "-C",
        "--workspace",
        type=Path,
        default=None,
        help="workspace folder (default: current directory)",
    )
    parser.add_argument("-m", "--model", help="model id, or provider:model")
    parser.add_argument(
        "-b",
        "--backend",
        help="backend (provider) for model ids given without one, e.g. bedrock or commandcode",
    )
    parser.add_argument(
        "-e",
        "--effort",
        choices=["default", *EFFORTS],
        help="reasoning effort (default: the provider's; not every model supports every level)",
    )
    parser.add_argument(
        "-i",
        "--image",
        type=Path,
        action="append",
        metavar="PATH",
        help="attach an image to the -p prompt (repeatable)",
    )
    parser.add_argument("-r", "--resume", metavar="ID", help="resume a session")
    parser.add_argument(
        "-c",
        "--continue",
        dest="cont",
        action="store_true",
        help="continue the most recent session in this workspace",
    )
    parser.add_argument(
        "--confirm", action="store_true", help="ask before write/edit/python and other tool calls"
    )
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.image and args.prompt is None:
        parser.error("-i/--image goes with -p; in a session, ask the agent to read the file")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        for noisy in ("mcp", "httpx", "mcp.server.lowlevel.server"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
    # Even with -v: botocore's debug log prints signed request headers, including the
    # AWS session token, and urllib3's adds nothing ToolLoom's own lines don't.
    for chatty in ("botocore", "boto3", "urllib3"):
        logging.getLogger(chatty).setLevel(logging.INFO if args.verbose else logging.WARNING)

    from .config import load_config, select_backend

    workspace = (args.workspace or Path.cwd()).expanduser().resolve()
    if workspace.exists() and not workspace.is_dir():
        parser.error(f"workspace {workspace} is a file, not a folder")

    if args.command == "mcp-server":
        from .tools.builtin import create_server

        create_server(workspace).run("stdio")
        return 0

    config = load_config(workspace)
    if args.backend:
        if args.backend not in config.providers:
            parser.error(f"unknown backend {args.backend!r}; configured: "
                         + ", ".join(sorted(config.providers)))
        select_backend(config, args.backend)  # the same model rule as TOOLLOOM_PROVIDER

    if args.command == "agent-server":
        from .interfaces.mcp_agent import run_agent_server

        if args.effort:
            config.effort = None if args.effort == "default" else args.effort
        run_agent_server(config, workspace, args.model)
        return 0

    if args.command == "web":
        try:
            from .interfaces.web.server import run_web
        except ImportError:
            print("The web UI needs extras: pip install 'toolloom[web]'", file=sys.stderr)
            return 1
        if args.model:
            config.model = args.model
        if args.effort:
            config.effort = None if args.effort == "default" else args.effort
        run_web(config, args.host, args.port, workspace=workspace)
        return 0

    from .core.session import SessionStore
    from .interfaces.cli import run_cli

    resume = args.resume
    if args.cont and not resume:
        for meta in SessionStore(config.sessions_dir).list():
            if Path(meta["workspace"]) == workspace:
                resume = meta["id"]
                break
    return run_cli(
        config,
        workspace=workspace,
        model=args.model,
        effort=args.effort,
        prompt=args.prompt,
        resume=resume,
        confirm=args.confirm,
        images=args.image,
    )


if __name__ == "__main__":
    sys.exit(main())
