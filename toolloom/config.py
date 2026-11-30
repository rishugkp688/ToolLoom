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

import json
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
    system_prompt_extra: str | None = None
    host: str = "127.0.0.1"
    port: int = 8000

    @property
    def sessions_dir(self) -> Path:
        return self.home / "sessions"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc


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
            if key == "providers" and isinstance(value, dict):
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
    cfg.mcp_servers = global_config.get("mcpServers", global_config.get("mcp_servers", {}))
    for key in ("model", "default_provider", "python", "system_prompt_extra", "host", "port"):
        if key in merged:
            setattr(cfg, key, merged[key])
    try:
        cfg.effort = check_effort(os.environ.get("TOOLLOOM_EFFORT") or merged.get("effort"))
    except ValueError as exc:
        raise SystemExit(f"Invalid effort setting: {exc}") from exc
    cfg.context_windows = merged.get("context_windows", {})
    for key, value in merged.get("context", {}).items():
        if hasattr(cfg.context, key):
            setattr(cfg.context, key, value)
    if "max_steps" in merged:
        cfg.agent.max_steps = int(merged["max_steps"])
    if "max_output_tokens" in merged:
        cfg.agent.max_output_tokens = int(merged["max_output_tokens"])

    # environment overrides (also keeps the old .env working)
    env = os.environ
    cc = cfg.providers.setdefault("commandcode", dict(DEFAULT_PROVIDERS["commandcode"]))
    if env.get("COMMANDCODE_BASE_URL"):
        cc["base_url"] = env["COMMANDCODE_BASE_URL"]
    cfg.model = env.get("TOOLLOOM_MODEL") or env.get("COMMANDCODE_MODEL") or cfg.model
    cfg.default_provider = env.get("TOOLLOOM_PROVIDER", cfg.default_provider)
    cfg.host = env.get("TOOLLOOM_HOST", cfg.host)
    cfg.port = int(env.get("TOOLLOOM_PORT", cfg.port))
    if env.get("MODEL_CONTEXT_WINDOW"):
        # Reinsert last so the env override also wins over a provider-qualified alias.
        cfg.context_windows.pop(cfg.model, None)
        cfg.context_windows[cfg.model] = int(env["MODEL_CONTEXT_WINDOW"])
    return cfg
