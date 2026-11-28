# Configuration

Everything is optional. With only `COMMANDCODE_API_KEY` set, ToolLoom runs with the
Command Code provider and the default model.

Settings are layered, and each layer overrides the one before it:

1. built-in defaults,
2. `~/.toolloom/config.json`,
3. `<workspace>/.toolloom/config.json`,
4. environment variables, including those loaded from `.env`.

`.env` files are read from the workspace, the current folder and `~/.toolloom/`, in
that order. A variable that is already set is never overwritten.

## config.json

```json
{
  "model": "deepseek/deepseek-v4-flash",
  "default_provider": "commandcode",
  "providers": {
    "ollama":    {"type": "openai", "base_url": "http://localhost:11434/v1"},
    "lmstudio":  {"type": "openai", "base_url": "http://localhost:1234/v1"},
    "anthropic": {"type": "anthropic", "base_url": "https://api.anthropic.com/v1",
                  "api_key_env": "ANTHROPIC_API_KEY"}
  },
  "mcpServers": {
    "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
               "env": {"GITHUB_TOKEN": "..."}},
    "docs":   {"url": "https://example.com/mcp", "mode": "direct"}
  },
  "context": {"compact_at": 0.8, "max_tool_output_chars": 30000},
  "context_windows": {"ollama:qwen3:8b": 32768},
  "max_steps": 200,
  "max_output_tokens": 16000
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `model` | `deepseek/deepseek-v4-flash` | Model used for new sessions |
| `default_provider` | `commandcode` | Provider for model ids without a `provider:` prefix |
| `providers` | `commandcode`, `ollama` | Named providers, merged with the defaults |
| `mcpServers` | none | External MCP servers (see below) |
| `context` | see below | Context management thresholds |
| `context_windows` | none | Window sizes for models whose provider doesn't report one |
| `max_steps` | `200` | Model calls allowed per turn |
| `max_output_tokens` | provider default | Output token limit per model call |
| `python` | this interpreter | Python executable for the kernel, e.g. a project's `.venv/bin/python` (any Python 3.11+; it needs no packages) |
| `system_prompt_extra` | none | Text appended to the system prompt |
| `host`, `port` | `127.0.0.1`, `8000` | Where `toolloom web` listens |

## Providers and models

A provider entry has a `type`, a `base_url`, and optionally `api_key` (literal),
`api_key_env` (the name of an environment variable holding the key) and `headers`.

| `type` | Speaks | Use for |
| --- | --- | --- |
| `openai` | `/chat/completions` | Ollama, LM Studio, vLLM, OpenRouter, OpenAI and any compatible server |
| `anthropic` | `/messages` | Anthropic's API, with extended thinking and prompt caching |
| `commandcode` | both | Command Code: Claude models go to `/messages`, everything else to `/chat/completions` |

Models are referenced as `model` (uses the default provider) or `provider:model`:

```bash
toolloom -m deepseek/deepseek-v4-flash      # default provider
toolloom -m ollama:qwen3:8b                 # the "ollama" provider, model "qwen3:8b"
toolloom -m anthropic:claude-sonnet-5-5
```

To use images, pick a model that accepts them. ToolLoom sends images in each
provider's own format, and a model that can't take them returns an error.

The context window is taken from the provider's model list when it reports one.
Otherwise it comes from `context_windows`, then `MODEL_CONTEXT_WINDOW`, then a
default of 128,000 tokens. Requests that fail with 408, 429 or 5xx are retried with
backoff, honouring `Retry-After`.

## MCP servers

`mcpServers` has the same shape as Claude Desktop's configuration, so you can paste
an existing block (the web UI's Settings can import one).

| Key | Meaning |
| --- | --- |
| `command`, `args`, `env`, `cwd` | Start a local server over stdio |
| `url`, `headers` | Connect to a remote server over Streamable HTTP |
| `transport` (or `type`) | `"sse"` for legacy SSE servers; inferred when the URL ends in `/sse` |
| `mode` | `"code"` (default): Python functions in the kernel. `"direct"`: model tools named `server__tool` |
| `timeout` | Seconds per call (default 300) |
| `disabled` | `true` skips the server |

Use `code` mode unless a server's tools need to be called one at a time by the model.
In code mode the agent can loop, filter and combine results in one Python cell, and
the tool descriptions cost far fewer tokens.

Servers added or edited from the web UI are saved to `~/.toolloom/config.json` and
attached to running sessions immediately. Servers in a project's
`.toolloom/config.json` start whenever a session opens in that project; see the
[safety model](safety.md).

## Context management

The `context` object tunes [context management](architecture.md#context-management):

| Key | Default | Meaning |
| --- | --- | --- |
| `max_tool_output_chars` | `30000` | Larger tool outputs are spilled to a file |
| `prune_at` | `0.55` | Fraction of the window at which old tool outputs are pruned |
| `compact_at` | `0.80` | Fraction of the usable window at which history is compacted |
| `keep_recent_fraction` | `0.25` | Part of the window kept word for word after compaction |
| `protect_recent_tool_tokens` | `40000` | Recent tool output that pruning never touches |
| `reserve_output_tokens` | `16000` | Room left for the reply |

## Environment variables

| Variable | Meaning |
| --- | --- |
| `COMMANDCODE_API_KEY` | API key for the default Command Code provider |
| `COMMANDCODE_BASE_URL` | Override the Command Code endpoint |
| `COMMANDCODE_MODEL`, `TOOLLOOM_MODEL` | Default model (`TOOLLOOM_MODEL` wins) |
| `TOOLLOOM_PROVIDER` | Default provider for bare model ids |
| `TOOLLOOM_HOME` | Data folder (default `~/.toolloom`) |
| `TOOLLOOM_HOST`, `TOOLLOOM_PORT` | Web server address |
| `MODEL_CONTEXT_WINDOW` | Context window for the default model |
| `NO_COLOR` | Disable colour in the terminal |

## System prompt and instructions

The system prompt is assembled on every step from:

1. the base prompt, which tells the agent to work skills-first and in Python, or your
   own version in `~/.toolloom/system_prompt.md`,
2. the environment: workspace, OS, date and which common programs are installed,
3. the built-in tools' guidance and the Code Mode API,
4. the skills and toolbox modules found,
5. instruction files: `~/.toolloom/AGENTS.md`, then the project's `AGENTS.md`,
   `CLAUDE.md` and `.toolloom/AGENTS.md` (each truncated at 20,000 characters),
6. `system_prompt_extra` from the config.

The web UI's Settings → System prompt edits these files and shows the assembled
result.

## Where data lives

| Path | Contents |
| --- | --- |
| `~/.toolloom/sessions/` | Transcripts (`<id>.jsonl`) and their metadata (`<id>.meta.json`) |
| `~/.toolloom/skills/` | Global skills |
| `~/.toolloom/tools/` | Global toolbox modules, importable in every kernel |
| `~/.toolloom/config.json` | Global configuration |
| `~/.toolloom/AGENTS.md` | Global instructions |
| `~/.toolloom/system_prompt.md` | Base prompt override |
| `<project>/.toolloom/skills/`, `tools/`, `config.json`, `AGENTS.md` | The same, for one project |
| `<project>/.toolloom/outputs/` | Spilled tool outputs |
| `<project>/.toolloom/bg/` | Logs of background processes started with `bg()` |
| `<project>/.toolloom/uploads/` | Files attached in the web UI |

Add `.toolloom/outputs/`, `.toolloom/bg/` and `.toolloom/uploads/` to a project's
`.gitignore`; keep `.toolloom/skills/` and `.toolloom/tools/` if you want to share
them with the project.

Skills in `.claude/skills/` (project) and `~/.claude/skills/` are read too.
