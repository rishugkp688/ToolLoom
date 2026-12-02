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
| `providers` | `commandcode`, `ollama`, and `bedrock` when boto3 is installed | Named providers. An entry with a built-in name extends it, so `{"commandcode": {"efforts": ["low"]}}` keeps its type and URL; a project entry extends the global one the same way |
| `mcpServers` | none | External MCP servers (see below) |
| `context` | see below | Context management thresholds |
| `context_windows` | none | Window sizes per model reference; they override what the provider reports. `model` and `<default provider>:model` name the same model |
| `max_steps` | `200` | Model calls allowed per turn |
| `max_output_tokens` | per model | Output token limit per model call. Unset: 32000 for Claude 3.7 and later and for other `/messages` models, 8192 for Claude 3.5, 4096 for older Claude; on Bedrock Converse 8192 (2048 for Llama); OpenAI-compatible endpoints get none, so they decide |
| `effort` | provider default | Reasoning effort for new sessions: `low`, `medium`, `high`, `xhigh` or `max` (see below) |
| `python` | this interpreter | Python executable for the kernel, e.g. a project's `.venv/bin/python` (any Python 3.11+; it needs no packages) |
| `checkpoints` | `true` | Snapshot the workspace before and after each turn, so `/undo` and `/rewind` can put files back (needs `git`; see [Undo and rewind](architecture.md#undo-and-rewind)) |
| `system_prompt_extra` | none | Text appended to the system prompt |
| `host`, `port` | `127.0.0.1`, `8000` | Where `toolloom web` listens |
| `allowed_hosts` | none | Extra `Host` names the web UI accepts (e.g. a LAN name). Global config only |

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
| `bedrock` | AWS `bedrock-runtime` | Amazon Bedrock: Claude models through `InvokeModel` with the Anthropic Messages body (thinking, effort and prompt caching as on Anthropic's API), every other model through the Converse API. Needs `toolloom[bedrock]` (boto3) |

Models are referenced as `model` (uses the default provider) or `provider:model`:

```bash
toolloom -m deepseek/deepseek-v4-flash      # default provider
toolloom -m ollama:qwen3:8b                 # the "ollama" provider, model "qwen3:8b"
toolloom -m anthropic:claude-sonnet-5-5
toolloom -m bedrock:us.anthropic.claude-opus-5-5
toolloom -b bedrock                         # Bedrock for bare ids, and its default model
```

### Backends: who serves the model

The same model can be reachable through more than one provider (Claude through
Command Code, Anthropic and Bedrock, say), so ToolLoom always says which one, called
the backend, a request goes to:

- `-b/--backend <name>` (or `TOOLLOOM_PROVIDER`) picks the backend for model ids
  given without a `backend:` prefix. Without an explicit model (`-m`,
  `TOOLLOOM_MODEL`, or `COMMANDCODE_MODEL` when the backend is `commandcode`), the
  model becomes that backend's `default_model` when it has one. A backend set only
  by `default_provider` in config.json uses config.json's `model` if set, else its
  `default_model`.
- In the terminal, `/backend` lists the backends and `/backend <name>` moves the
  session there: the same model if that backend lists it, else its `default_model`;
  without one it keeps the model id and warns that the backend doesn't list it.
  `/model <id>` gives the same warning for an id its backend doesn't list (a typo, say),
  as does the web UI's model switch. It only warns: some backends serve ids they don't
  list, and a backend that lists no models is never second-guessed.
  `/models [backend]` lists the models per backend. Each turn ends with a dim
  `· via <backend> · <model>` line (on stderr, so `-p` output stays clean).
- In the web UI the model pill carries a backend badge, the model picker has a tab
  per backend, and each turn's footer reads `<model> · via <backend>`.
- Every assistant message in the transcript records its `provider`, and a session
  stores its model as `backend:model`, so resuming it later goes to the same backend
  even if the default changed.

### Amazon Bedrock

A checkout's plain `uv sync` already installs boto3 (it is in the default `dev`
group); for a pip or `uv tool` install, add the extra (`toolloom[web,bedrock]`). The
`bedrock` backend is then built in. It uses the standard AWS credential chain
(environment variables, `~/.aws/credentials`, SSO, `AWS_PROFILE`) and needs a region
(`AWS_REGION`, `AWS_DEFAULT_REGION` or the profile's). No API key is involved.

```json
{"providers": {"bedrock": {"region": "us-east-1", "profile": "saml",
                           "default_model": "us.anthropic.claude-opus-5-5"}}}
```

| Key | Meaning |
| --- | --- |
| `region` | AWS region (default: `AWS_REGION`, then `AWS_DEFAULT_REGION`, then the profile's) |
| `profile` | Named profile from `~/.aws/config` / `~/.aws/credentials` (default: `AWS_PROFILE`) |
| `endpoint_url` | A VPC endpoint or other `bedrock-runtime` URL |
| `default_model` | Model used when Bedrock is picked without one (default `us.anthropic.claude-opus-5-5`) |

The model list combines the account's cross-region inference profiles (`us.`, `eu.`,
`apac.`, `global.` ids, which newer models require) with on-demand text models.
Bedrock doesn't report context windows; ToolLoom uses the published ones for Claude,
Nova, Llama, gpt-oss and DeepSeek, and 128K otherwise (override with
`context_windows`). Errors keep Bedrock's own code: `AccessDeniedException` (the
identity may not use that model; organisation policies can deny single models),
`ExpiredTokenException` (sign in again) and `ThrottlingException` (retried).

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
| `bedrock` | as `anthropic` for Claude models; `reasoning_effort` in `additionalModelRequestFields` for `openai.*` (gpt-oss) | Claude: as `anthropic`; gpt-oss: `low`, `medium`, `high`; none on other models |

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
| `startup_timeout` | Seconds to start and list tools before the server counts as failed (default 30) |
| `disabled` | `true` skips the server |

Use `code` mode unless a server's tools need to be called one at a time by the model.
In code mode the agent can loop, filter and combine results in one Python cell, and
the tool descriptions cost far fewer tokens.

The web UI's MCP settings edit the global server list in `~/.toolloom/config.json`.
A config with a wrong value (an unknown `mode`, a `timeout` that isn't a number) is
refused with a 422 and is not saved.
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
| `TOOLLOOM_PROVIDER` | Default backend (provider) for bare model ids; without an explicit model (see above), also that backend's `default_model` |
| `TOOLLOOM_BEDROCK_REGION`, `TOOLLOOM_BEDROCK_PROFILE`, `TOOLLOOM_BEDROCK_MODEL` | Bedrock's `region`, `profile` and `default_model` |
| `AWS_REGION`, `AWS_PROFILE`, `AWS_ACCESS_KEY_ID`… | The usual AWS settings, read by boto3 |
| `TOOLLOOM_EFFORT` | Default reasoning effort (overrides `effort` in `config.json`) |
| `TOOLLOOM_HOME` | Data folder (default `~/.toolloom`) |
| `TOOLLOOM_HOST`, `TOOLLOOM_PORT` | Web server address |
| `TOOLLOOM_ALLOWED_HOSTS` | Comma-separated extra `Host` names for the web UI |
| `MODEL_CONTEXT_WINDOW` | Context window for the default model |
| `TOOLLOOM_MAX_DEPTH` | How deep [subagents](extending.md#toolloom-as-a-subagent) may nest (default 2) |
| `TOOLLOOM_SUBAGENT_IDLE` | Seconds a [subagent server](extending.md#toolloom-as-a-subagent) keeps an idle session's kernel (default 900) |
| `TOOLLOOM_DEPTH` | Set by `toolloom agent-server` for what it starts; don't set it yourself |
| `NO_COLOR` | Disable colour in the terminal |

## Windows

Everything runs natively. The differences the agent sees:

- `sh()` and `bg()` run commands in `cmd.exe` (the system prompt says so); chain
  with `&&`, or use `powershell -NoProfile -Command "..."`.
- Stopping a turn interrupts the running cell with a Ctrl-Break that the kernel turns
  into `KeyboardInterrupt`, so its state survives, as on POSIX. A host without a
  console (some windowless MCP clients) kills and restarts the kernel instead.
- Timeouts, `stop()` and kernel restarts end the whole process tree
  (`taskkill /T`).
- Sessions are locked across processes with `msvcrt` byte-range locks.
- If `uv sync` fails to hardlink files in a OneDrive folder, use `UV_LINK_MODE=copy`.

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
| `~/.toolloom/checkpoints/` | File checkpoints: one shadow git repository per workspace (`<hash>.git`), never inside the project |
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
