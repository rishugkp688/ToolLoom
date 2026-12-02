"""Configuration: defaults < ~/.toolloom/config.json < <workspace>/.toolloom/config.json < env.

Example config.json:

{
  "model": "deepseek/deepseek-v4-flash",
  "providers": {
    "ollama": {"type": "openai", "base_url": "http://localhost:11434/v1"}
  },
  "mcpServers": {
    "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"]},
    "docs":   {"url": "https://example.com/mcp", "mode": "direct"}
  },
  "context": {"compact_at": 0.8},
  "max_steps": 200
}
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core.agent import AgentConfig
from .core.context import ContextConfig
from .llm.types import check_effort

# The folder above the package: a source checkout's root (where `.env.example` lives).
CHECKOUT = Path(__file__).resolve().parent.parent

DEFAULT_PROVIDERS: dict[str, dict[str, Any]] = {
    "commandcode": {
        "type": "commandcode",
        "base_url": "https://api.commandcode.ai/provider/v1",
        "api_key_env": "COMMANDCODE_API_KEY",
    },
    "ollama": {"type": "openai", "base_url": "http://localhost:11434/v1"},
}
# Amazon Bedrock, when boto3 is installed (pip install 'toolloom[bedrock]'). It uses the
# standard AWS credential chain and AWS_REGION; "region"/"profile" override them.
if importlib.util.find_spec("boto3") is not None:
    DEFAULT_PROVIDERS["bedrock"] = {
        "type": "bedrock",
        # used when the backend is picked without a model (-b bedrock). A US
        # cross-region inference profile; elsewhere use eu./apac./global. ids
        # (TOOLLOOM_BEDROCK_MODEL or "default_model" in config.json).
        "default_model": "us.anthropic.claude-opus-5-5",
    }


@dataclass
class Config:
    home: Path
    model: str = "deepseek/deepseek-v4-flash"
    effort: str | None = None  # default reasoning effort for new sessions (None: provider's)
    default_provider: str = "commandcode"
    providers: dict[str, dict[str, Any]] = field(default_factory=lambda: dict(DEFAULT_PROVIDERS))
    # Global servers. Runtime overlays each session's project config when it opens.
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    context: ContextConfig = field(default_factory=ContextConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    context_windows: dict[str, int] = field(default_factory=dict)
    python: str | None = None  # interpreter for the kernel; default: this one
    checkpoints: bool = True  # snapshot the workspace each turn, for undo and rewind
    system_prompt_extra: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000
    # Extra Host names the web UI accepts (e.g. a LAN name). Global config/env only.
    allowed_hosts: list[str] = field(default_factory=list)
    # What the config files chose, so a backend picked later (-b) can redo the choice:
    # "default_provider" and "model" from config.json (None: not set there).
    file_provider: str = field(default="commandcode", repr=False)
    file_model: str | None = field(default=None, repr=False)

    @property
    def sessions_dir(self) -> Path:
        return self.home / "sessions"


BUILTIN_MODEL = Config.model  # the built-in default model (Command Code's)


def use_backend_default(cfg: Config) -> None:
    """Switch the default model to the default backend's own default_model, if it has
    one (another backend's model id would not exist there)."""
    spec = cfg.providers.get(cfg.default_provider)
    if isinstance(spec, dict) and spec.get("default_model"):
        cfg.model = str(spec["default_model"])


def select_backend(cfg: Config, backend: str | None = None) -> None:
    """Make `backend` (when given) the default backend and pick the default model by
    one rule (shared by TOOLLOOM_PROVIDER and -b):

    1. an explicit model wins: TOOLLOOM_MODEL, or COMMANDCODE_MODEL when the backend
       is commandcode (a -m model is applied by the caller);
    2. a backend other than config.json's: that backend's own default_model, if any;
    3. config.json's backend: config.json's "model", else the backend's default_model.
    """
    if backend:
        cfg.default_provider = backend
    env = os.environ
    explicit = env.get("TOOLLOOM_MODEL") or (
        env.get("COMMANDCODE_MODEL") if cfg.default_provider == "commandcode" else None
    )
    spec = cfg.providers.get(cfg.default_provider)
    own = spec.get("default_model") if isinstance(spec, dict) else None
    if not own and cfg.default_provider == "commandcode":
        own = BUILTIN_MODEL  # the built-in default model is Command Code's
    own = str(own) if own else None
    if explicit:
        cfg.model = explicit
    elif cfg.default_provider != cfg.file_provider:
        cfg.model = own or cfg.file_model or BUILTIN_MODEL
    else:
        cfg.model = cfg.file_model or own or BUILTIN_MODEL
    if env.get("MODEL_CONTEXT_WINDOW"):
        # Reinsert last so the env override also wins over a provider-qualified alias.
        cfg.context_windows.pop(cfg.model, None)
        cfg.context_windows[cfg.model] = _int("MODEL_CONTEXT_WINDOW", env["MODEL_CONTEXT_WINDOW"])


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc
    except OSError as exc:
        raise SystemExit(f"Cannot read {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"Invalid config in {path}: expected a JSON object {{...}}, "
                         f"not {type(data).__name__}")
    return data


def _bad(key: str, expected: str, value: Any) -> SystemExit:
    return SystemExit(f"Invalid config setting {key!r}: expected {expected}, got {value!r}")


def _int(key: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise _bad(key, "a whole number", value)
    # 8000.0 is fine; 8000.7, Infinity and NaN (Python's JSON accepts both) are not
    if isinstance(value, float) and not value.is_integer():
        raise _bad(key, "a whole number", value)
    try:
        return int(value)
    except (ValueError, OverflowError):
        raise _bad(key, "a whole number", value) from None


def _number(key: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise _bad(key, "a number", value)
    try:
        number = float(value)
    except (ValueError, OverflowError):
        raise _bad(key, "a number", value) from None
    if not math.isfinite(number):
        raise _bad(key, "a finite number", value)
    return number


def _object(key: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _bad(key, "a JSON object {...}", value)
    return value


def _load_dotenv(paths: list[Path]) -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover
        return
    for path in paths:
        if path.is_file():
            load_dotenv(path, override=False)


def load_config(workspace: Path | None = None) -> Config:
    workspace = Path(workspace or os.getcwd())
    _load_dotenv([workspace / ".env", Path.cwd() / ".env"])
    home = Path(os.environ.get("TOOLLOOM_HOME", Path.home() / ".toolloom")).expanduser().resolve()
    # Last, the .env of the ToolLoom checkout itself: an MCP client such as Codex starts
    # `uv run --project <checkout> toolloom agent-server` from its own project folder.
    _load_dotenv([home / ".env", CHECKOUT / ".env"])

    merged: dict[str, Any] = {"providers": {n: dict(p) for n, p in DEFAULT_PROVIDERS.items()}}
    global_config = _read_json(home / "config.json")
    for layer in (global_config, _read_json(workspace / ".toolloom" / "config.json")):
        for key, value in layer.items():
            if key == "providers":
                _object("providers", value)
                # per provider, so {"commandcode": {"efforts": [...]}} adds to the
                # built-in entry instead of replacing its type and base_url
                for name, spec in value.items():
                    base = merged["providers"].get(name, {})
                    merged["providers"][name] = (
                        {**base, **spec} if isinstance(spec, dict) else spec
                    )
            elif isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value

    cfg = Config(home=home)
    cfg.providers = merged["providers"]
    cfg.mcp_servers = _object(
        "mcpServers", global_config.get("mcpServers", global_config.get("mcp_servers", {}))
    )
    for name, server in cfg.mcp_servers.items():
        _object(f"mcpServers.{name}", server)
    for key in ("model", "default_provider", "python", "system_prompt_extra", "host"):
        if merged.get(key) is not None:
            if not isinstance(merged[key], str):
                raise _bad(key, "a string", merged[key])
            setattr(cfg, key, merged[key])
    if "port" in merged:
        cfg.port = _int("port", merged["port"])
    try:
        cfg.effort = check_effort(os.environ.get("TOOLLOOM_EFFORT") or merged.get("effort"))
    except ValueError as exc:
        raise SystemExit(f"Invalid effort setting: {exc}") from exc
    cfg.context_windows = {
        str(ref): _int(f"context_windows.{ref}", window)
        for ref, window in _object("context_windows", merged.get("context_windows", {})).items()
    }
    for key, value in _object("context", merged.get("context", {})).items():
        default = getattr(cfg.context, key, None)
        if isinstance(default, int):
            setattr(cfg.context, key, _int(f"context.{key}", value))
        elif isinstance(default, float):
            setattr(cfg.context, key, _number(f"context.{key}", value))
    if "checkpoints" in merged:
        # a real bool only: bool("false") is True and would silently keep snapshots on
        if not isinstance(merged["checkpoints"], bool):
            raise _bad("checkpoints", "true or false", merged["checkpoints"])
        cfg.checkpoints = merged["checkpoints"]
    if "max_steps" in merged:
        cfg.agent.max_steps = _int("max_steps", merged["max_steps"])
    if merged.get("max_output_tokens") is not None:  # null: the provider's default
        cfg.agent.max_output_tokens = _int("max_output_tokens", merged["max_output_tokens"])

    # environment overrides (also keeps the old .env working)
    env = os.environ
    cc = cfg.providers.setdefault("commandcode", dict(DEFAULT_PROVIDERS["commandcode"]))
    if env.get("COMMANDCODE_BASE_URL"):
        cc["base_url"] = env["COMMANDCODE_BASE_URL"]
    bedrock = cfg.providers.get("bedrock")
    if isinstance(bedrock, dict):
        if env.get("TOOLLOOM_BEDROCK_REGION"):
            bedrock["region"] = env["TOOLLOOM_BEDROCK_REGION"]
        if env.get("TOOLLOOM_BEDROCK_PROFILE"):
            bedrock["profile"] = env["TOOLLOOM_BEDROCK_PROFILE"]
        if env.get("TOOLLOOM_BEDROCK_MODEL"):
            bedrock["default_model"] = env["TOOLLOOM_BEDROCK_MODEL"]
    cfg.file_provider = cfg.default_provider
    cfg.file_model = str(merged["model"]) if merged.get("model") else None
    select_backend(cfg, env.get("TOOLLOOM_PROVIDER"))
    cfg.host = env.get("TOOLLOOM_HOST", cfg.host)
    cfg.port = _int("port (or TOOLLOOM_PORT)", env.get("TOOLLOOM_PORT", cfg.port))
    # Not from a project config: a cloned repo must not widen the Host check.
    hosts = global_config.get("allowed_hosts") or []
    if isinstance(hosts, str):
        hosts = [hosts]
    if not isinstance(hosts, list):
        raise _bad("allowed_hosts", "a list of host names", hosts)
    hosts = [str(h) for h in hosts]
    hosts += [h.strip() for h in env.get("TOOLLOOM_ALLOWED_HOSTS", "").split(",") if h.strip()]
    cfg.allowed_hosts = hosts
    return cfg
