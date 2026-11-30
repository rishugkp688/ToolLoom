# Configuration

Everything is optional. With only `COMMANDCODE_API_KEY` set, ToolLoom runs with the
Command Code provider and the default model.

Settings are layered, and each layer overrides the one before it:

1. built-in defaults,
2. `~/.toolloom/config.json`,
3. `<workspace>/.toolloom/config.json`,
4. environment variables, including those loaded from `.env`.

`.env` files are read from the workspace, the current folder, the ToolLoom data
folder and, last, the ToolLoom checkout (the folder with `.env.example`), in that
order. The checkout's `.env` lets an MCP client that starts
`uv run --project <checkout> toolloom agent-server` in its own folder find your key.
Set `TOOLLOOM_HOME` in the shell, workspace or current folder to select the data
folder before its `.env` and `config.json` are read. A variable that is already set
keeps its value, so an earlier file, or the shell, wins.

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
  "max_output_tokens": 16000,
  "effort": "high"
}
```

| Key | Default | Meaning |
| --- | --- | --- |
| `model` | `deepseek/deepseek-v4-flash` | Model used for new sessions |
| `default_provider` | `commandcode` | Provider for model ids without a `provider:` prefix |
| `providers` | `commandcode`, `ollama` | Named providers. An entry with a built-in name extends it, so `{"commandcode": {"efforts": ["low"]}}` keeps its type and URL; a project entry extends the global one the same way |
| `mcpServers` | none | External MCP servers (see below) |
| `context` | see below | Context management thresholds |
| `context_windows` | none | Window sizes per model reference; they override what the provider reports. `model` and `<default provider>:model` name the same model |
| `max_steps` | `200` | Model calls allowed per turn |
| `max_output_tokens` | provider default | Output token limit per model call |
| `effort` | provider default | Reasoning effort for new sessions: `low`, `medium`, `high`, `xhigh` or `max` (see below) |
| `python` | this interpreter | Python executable for the kernel, e.g. a project's `.venv/bin/python` (any Python 3.11+; it needs no packages) |
| `system_prompt_extra` | none | Text appended to the system prompt |
| `host`, `port` | `127.0.0.1`, `8000` | Where `toolloom web` listens |

## Providers and models

A provider entry has a `type`, a `base_url`, and optionally `api_key` (literal),
`api_key_env` (the name of an environment variable holding the key), `headers`, and
`efforts`: the reasoning-effort levels its models accept, when they differ from what
the adapter assumes (see [reasoning effort](#reasoning-effort)).

| `type` | Speaks | Use for |
| --- | --- | --- |
| `openai` | `/chat/completions` | Ollama, LM Studio, vLLM, OpenRouter, OpenAI and any compatible server |
| `anthropic` | `/messages` | Anthropic's API, with prompt caching and readable thinking summaries |
| `commandcode` | both | Command Code: each model goes to the endpoint its model list names (`supported_endpoints`); Claude models use `/messages` |

Models are referenced as `model` (uses the default provider) or `provider:model`:

```bash
toolloom -m deepseek/deepseek-v4-flash      # default provider
toolloom -m ollama:qwen3:8b                 # the "ollama" provider, model "qwen3:8b"
toolloom -m anthropic:claude-sonnet-5-5
```

### Reasoning effort

Effort trades thoroughness for speed and cost: higher levels let the model think
longer before answering. Set a default with `effort` in `config.json` or
`TOOLLOOM_EFFORT`, per run with `toolloom -e high`, in the REPL with `/effort high`,
or with the effort picker next to the model in the web UI. Each session remembers
its own level, and a change applies from the next model call, even mid-turn.
`default` sends nothing, so the provider decides.

Each adapter declares effort levels for the interface. The session keeps the level
you chose when you switch models. ToolLoom sends the nearest supported level at or
below your choice, or the lowest available level if your choice is below them all.
For models with an empty list of levels, ToolLoom omits the field.

| Provider | Sent as | Levels |
| --- | --- | --- |
| `anthropic` | `output_config.effort` | All five on Claude 4.7 and later (Opus 5.5, Sonnet 5.5, Fable…); `low`–`high` and `max` on 4.6; `low`–`high` on Opus 4.5; none on older Claude models or on other models served over `/messages` |
| `openai` | `reasoning_effort` | `low`, `medium`, `high` |
| `commandcode` | as `anthropic` for models on `/messages`, as `openai` for the rest | the same |

The table describes ToolLoom's adapter defaults. To configure the levels your
endpoint accepts, declare them on the provider.

```json
"providers": {"vllm": {"type": "openai", "base_url": "http://localhost:8001/v1",
                       "efforts": ["low", "medium", "high", "xhigh"]}}
```

`"efforts"` applies to every model of that provider, replacing the built-in table;
`"efforts": []` turns the setting off for them.

On Claude 4.6 and later, ToolLoom asks for adaptive thinking with readable
summaries (`display: "summarized"` on 4.7 and later, where thinking text is
otherwise empty), which the web UI shows as collapsible reasoning and the terminal
shows dimmed. Older Claude models and other models on `/messages` get no thinking
setting. Thinking blocks are stored exactly as returned and sent back unchanged, as
the API requires.

To use images, pick a model that accepts them. ToolLoom sends images in each
provider's own format, and a model that can't take them returns an error.

The context window is taken from `context_windows` (or `MODEL_CONTEXT_WINDOW` for
the default model) when set, otherwise from the provider's model list when it
reports one, otherwise it defaults to 128,000 tokens. Streaming requests retry
HTTP 408, 429, 500, 502, 503, 504 and 529 up to three times, and so do failed
connections. A numeric `Retry-After` sets the delay in seconds, capped at 30 seconds.
If the error persists, it is reported as retryable. Other errors, such as a 401, are
reported at once.

## MCP servers

`mcpServers` has the same shape as Claude Desktop's configuration, so you can paste
an existing block (the web UI's Settings can import one).

| Key | Meaning |
| --- | --- |
| `command`, `args`, `env`, `cwd` | Start a local server over stdio |
| `url`, `headers` | Connect to a remote server over Streamable HTTP |
| `transport` (or `type`) | `"sse"` for legacy SSE servers; inferred when the URL ends in `/sse` |
| `mode` | `"code"` (default): Python functions in the kernel. `"direct"`: model tools named `server__tool` |
| `timeout` | Seconds per call (default 300; `0` for no limit) |
| `disabled` | `true` skips the server |

Use `code` mode unless a server's tools need to be called one at a time by the model.
In code mode the agent can loop, filter and combine results in one Python cell, and
the tool descriptions cost far fewer tokens.

The web UI's MCP settings edit the global server list in `~/.toolloom/config.json`.
A project can override or disable a global server by name in its own
`.toolloom/config.json`. Global edits reach open sessions that inherit that server.
Project-only servers start when a session opens in that project. The name
`workspace` is reserved for the four built-in tools. [Safety model](safety.md)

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
| `TOOLLOOM_EFFORT` | Default reasoning effort (overrides `effort` in `config.json`) |
| `TOOLLOOM_HOME` | Data folder (default `~/.toolloom`) |
| `TOOLLOOM_HOST`, `TOOLLOOM_PORT` | Web server address |
| `MODEL_CONTEXT_WINDOW` | Context window for the default model |
| `TOOLLOOM_MAX_DEPTH` | How deep [subagents](extending.md#toolloom-as-a-subagent) may nest (default 2) |
| `TOOLLOOM_DEPTH` | Set by `toolloom agent-server` for what it starts; don't set it yourself |
| `NO_COLOR` | Disable colour in the terminal |

## System prompt and instructions

The system prompt is assembled on every step from:

1. the base prompt, which tells the agent to work skills-first and in Python, or your
   own version in `~/.toolloom/system_prompt.md`,
2. the environment: workspace, OS, date, the kernel's Python interpreter and the
   command that installs packages into it, and which common programs are installed,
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
| `~/.toolloom/sessions/` | Transcripts (`<id>.jsonl`), their metadata (`<id>.meta.json`) and the lock held by the process running a turn (`<id>.lock`) |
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
