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
    default_provider: str = "commandcode"
    providers: dict[str, dict[str, Any]] = field(default_factory=lambda: dict(DEFAULT_PROVIDERS))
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
    home = Path(os.environ.get("TOOLLOOM_HOME", Path.home() / ".toolloom")).expanduser()
    workspace = Path(workspace or os.getcwd())
    _load_dotenv([workspace / ".env", Path.cwd() / ".env", home / ".env"])

    merged: dict[str, Any] = {}
    for layer in (
        _read_json(home / "config.json"),
        _read_json(workspace / ".toolloom" / "config.json"),
    ):
        for key, value in layer.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value

    cfg = Config(home=home)
    cfg.providers = {**DEFAULT_PROVIDERS, **merged.get("providers", {})}
    cfg.mcp_servers = merged.get("mcpServers", merged.get("mcp_servers", {}))
    for key in ("model", "default_provider", "python", "system_prompt_extra", "host", "port"):
        if key in merged:
            setattr(cfg, key, merged[key])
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
        cfg.context_windows.setdefault(cfg.model, int(env["MODEL_CONTEXT_WINDOW"]))
    return cfg
