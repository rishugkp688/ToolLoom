# Extending ToolLoom

Most new capabilities shouldn't need a code change. Reach for them in this order:

1. **A skill or a toolbox module.** Instructions and scripts for a kind of task, or a
   Python helper the agent imports. See [Skills and Python](skills-and-python.md).
2. **An MCP server.** An existing integration, used from Python through Code Mode.
3. **A code change.** A new LLM provider or a new interface, described below. New
   built-in tools are off the table by design; make the kernel more capable instead.

## Adding an MCP server

Add it to `mcpServers` in `config.json` (see
[configuration](configuration.md#mcp-servers)) or from the web UI's Settings. In the
default Code Mode its tools become `mcp.<server>.<tool>()` functions in the kernel; see
[MCP servers, through Python](skills-and-python.md#mcp-servers-through-python).

When a turn is stopped during a call, ToolLoom sends the server MCP's
`notifications/cancelled` for that request. The Python SDK's servers cancel the
handler on their own; a server written another way should stop the work too.

## Adding an LLM provider

If the backend speaks the OpenAI or Anthropic format, no code is needed: add a
`providers` entry. For a different wire format, write an adapter in `toolloom/llm/`:

1. Create `toolloom/llm/<name>.py` and subclass `HttpProvider` (`llm/base.py`) to get
   retrying SSE requests, API-key redaction in error messages and the `efforts`
   config override. (An API with its own SDK or signing, such as Amazon Bedrock, can
   implement the `Provider` protocol in `llm/base.py` directly.)
2. Implement `stream(model=, system=, messages=, tools=, max_tokens=, effort=)`.
   Translate the neutral `Message` and `ToolSpec` types to the wire format, including
   the `images` on user and tool messages (see how `llm/openai.py` and
   `llm/anthropic.py` do it), then yield `TextDelta`, `ReasoningDelta` and
   `ToolCallDelta` while streaming, and finish with exactly one `Completion` holding
   the full message, `Usage` and stop reason.
3. Translate `effort` (a level from `llm.types.EFFORTS`, or `None` for the
   provider's default) to the API's own setting. The gateway has already lowered it
   to a level the model supports.
4. Implement `default_caps(model)` (or `capabilities(model)` without `HttpProvider`)
   returning a `ModelCaps` with the effort levels the model accepts, lowest first,
   or `()` for none. Interfaces show only these levels, and users can override them
   per provider with `"efforts"` in the config.
5. If the API needs parts of a response sent back exactly as they came (signed
   thinking blocks, for example), store them in `Message.raw` under your format's
   name and replay them from there, as `llm/anthropic.py` does. Nothing above the
   gateway reads `raw`.
6. Implement `list_models()` returning `ModelInfo` entries; include
   `context_window` when the API reports it.
7. Raise `ProviderError` for failures, with `status` set for HTTP errors, so
   context-overflow detection, retries and the error's `code` (`auth`, `rate_limit`,
   `server`…) work. For an error with no HTTP status, such as one sent inside the
   event stream or a stream that ends early, pass `code=` and `retryable=` yourself,
   as `llm/anthropic.py` does. Callers see these on the `error` event.
8. Register the class in `PROVIDER_TYPES` in `llm/gateway.py`. Its key is the
   `type` used in `config.json`. The gateway builds it as
   `cls(name=, base_url=, api_key=, headers=, [efforts=])`; an adapter configured by
   anything else (no `base_url`, as for Bedrock) gives itself a
   `from_spec(name, spec, **kwargs)` classmethod, as `llm/bedrock.py` does. Without
   one, a missing `base_url` makes the provider be skipped with a warning.

A provider that fronts models of several formats composes adapters:
`llm/commandcode.py` routes each model to the OpenAI or Anthropic adapter using the
`supported_endpoints` from its model list, and asks the chosen adapter for the
model's capabilities.

Keep all wire-format code inside your adapter: nothing above the gateway should know
it exists. Test it the way `tests/test_providers.py` does, against recorded payloads
through a mocked HTTP transport.

## Adding an interface

An interface consumes `Runtime` and the [event stream](architecture.md#the-event-stream)
and nothing else. A Slack bot, a TUI or an editor extension follows the same shape:

```python
import asyncio

from toolloom.config import load_config
from toolloom.core.runtime import Runtime


async def main() -> None:
    runtime = Runtime(load_config())
    try:
        live = await runtime.open(workspace="/path/to/project")
        async for event in live.run("summarise the open TODOs"):
            match event["type"]:
                case "text_delta":
                    print(event["text"], end="", flush=True)
                case "tool_start":
                    print(f"\n[{event['name']}]")
                case "error":
                    print(f"\nerror: {event['message']}")
    finally:
        await runtime.aclose()


asyncio.run(main())
```

Useful methods on the `AgentSession` that `open()` returns: `run(text, images=None)`,
`agent.steer(text, images=None)` (returns `False` when it couldn't be queued), `compact(focus=None)`, `set_model(model)`,
`set_effort(level)` (`None` or `"default"` for the provider's default),
`effort_info()` (the levels the model accepts and the one actually sent), `info()`,
`kernel.restart()`, and `turns()`, `undo()`, `redo()` and `rewind(turn_id, …)` (each
takes `preview=True` to report the file changes without making them; see
[Undo and rewind](architecture.md#undo-and-rewind)). They raise
`toolloom.core.runtime.RewindError` when there is nothing to do. Pass `approve=` to `open()` to confirm tool calls and
`effort=` to pick a level. Resume a session with `runtime.open(session_id)`. A session
another process is running opens read-only: `info()["external"]` is true, and `run()` and
`compact()` raise `toolloom.core.session.SessionBusy` until that turn ends.

Images are `toolloom.llm.types.Image` objects; `Image.from_file(path)` loads one for
`run()`, typed by its contents (it raises `ValueError` for a file that isn't a PNG,
JPEG, GIF or WebP image, whatever its name). Events carry images as `{"media_type", "data"}` dicts with base64 data.

If your interface needs something that isn't in the events, add it to the core, not
to the interface.

## Using ToolLoom's tools from another agent

The built-in server is a plain MCP server. Any MCP client, such as Claude Desktop,
Claude Code or another harness, can use the persistent Python kernel and file tools:

```bash
toolloom mcp-server -C /path/to/project     # stdio
```

```json
{"mcpServers": {"toolloom": {"command": "toolloom",
                             "args": ["mcp-server", "-C", "/path/to/project"]}}}
```

## ToolLoom as a subagent

`toolloom agent-server` is an MCP server that runs whole agent turns. A stronger,
pricier model (Claude Code, Codex) writes a precise brief and a cheaper model does
the token-heavy work: reading code, running tests and scans, iterating. Only a short
report comes back to the caller. It has three tools:

- `delegate(task, session_id?, workspace_dir?, model_id?, max_steps?, effort?)` runs the
  task and returns its outcome: the agent's final report, then `session_id`, the
  status, step and token counts, the files it created, modified or deleted, and the
  Python runs it made (each with its `call_id`, so `transcript` can show that check's
  real output). Pass `session_id` back to continue the same session; its history, model (unless
  `model_id` is given) and kernel state are kept (the 8 most recently used sessions stay warm; one idle for 15 minutes, or
  `TOOLLOOM_SUBAGENT_IDLE` seconds, is closed and its kernel ended, but its history
  still resumes). Without
  `workspace_dir` the subagent works in the calling ToolLoom session's folder, or for
  other clients in the server's folder; a relative `workspace_dir` is resolved
  against that folder.
- `delegate_parallel(tasks, workspace_dirs?, model_id?, max_steps?, effort?)` runs independent
  tasks at once, each in a fresh session, and returns one outcome per task in task
  order (a Python list in Code Mode, one text block per task for other clients).
- `transcript(session_id, tail?, call_id?)` shows what a session did, with short
  previews of tool results. Pass `call_id` for the recorded text of its latest
  matching result. For large results this includes the path to the full output in
  the subagent's workspace. It only reads the session file, so it's safe on a session
  another ToolLoom process is still running.

**The outcome.** Every delegation returns the report as text and the same outcome as
structured content, so a caller never has to parse prose. In Code Mode it's a dict.

```json
{"status": "completed", "stop_reason": "end_turn", "blocker": null,
 "session_id": "20261130-123235-b8873f", "report": "Created calc.py … output was 5.", "error": null,
 "files_changed": ["calc.py"], "files_deleted": [],
 "commands": [{"call_id": "call_9c9d…", "summary": "print(sh(\"python -c '…'\").out)", "ok": true}],
 "work": {"steps": 2, "tool_calls": 2, "tool_errors": 0, "input_tokens": 5450, "output_tokens": 260}}
```

- `status` is `completed`, `blocked`, `stopped` (the step limit, or another
  `stop_reason` such as `refusal`) or `failed`. The subagent ends its report with
  `OUTCOME: done` or `OUTCOME: blocked: <reason>`. ToolLoom strips that line from
  `report`, and on `blocked` puts the reason in `blocker`: the run finished, but the
  agent says the goal wasn't met (say contradictory tests, or a decision only you can
  make). A report with no such line counts as `completed`.
- `files_changed` and `files_deleted` compare the workspace before and after the run,
  so files changed from `python`, `sh()` or a script count, not only `write`/`edit`.
  Paths are relative to the workspace. The scan skips `.git`, `.toolloom`,
  `node_modules`, virtualenvs and caches, and stops comparing in a workspace with more than
  20,000 files (then only `write`/`edit` calls are listed). Parallel delegations
  sharing a folder are kept apart by what each one's `write`/`edit` calls and Python
  cells changed (the kernel records its own file writes); changes made by `sh()`,
  `bg()` or scripts in a shared folder can still be credited to the wrong one, so give
  parallel tasks their own folders when that matters.
- `commands` lists the last 20 Python runs.

**Failures.** A failed delegation is an MCP error result (`isError: true`), and in Code
Mode it raises `ToolError` with the text report. Its `error` always has the same keys:

```json
{"stage": "model_call", "provider": "commandcode", "model": "deepseek/deepseek-v4-flash",
 "code": "auth", "http_status": 401, "retryable": false,
 "message": "commandcode HTTP 401: …",
 "hint": "commandcode rejected the credentials (COMMANDCODE_API_KEY is not set in the agent server's environment). Set COMMANDCODE_API_KEY … and restart the agent server …"}
```

- `stage` is `model_call` (the provider refused or failed), `agent` (an unexpected
  failure inside ToolLoom, `code: internal`) or `start` (a task that couldn't start,
  say a bad `workspace_dir` or `session_id`, `code: invalid_request`).
- For model calls, `code` is one of `auth`, `rate_limit`, `not_found`, `context_overflow`,
  `server`, `connection`, `bad_request` or `provider`.
- `retryable` says whether the same call can succeed later, and `hint` says what to fix
  first. A 401 or 403 is never retryable: fix the key, then restart the server.
- `delegate` itself rejects a bad request (unknown `session_id`, a session another
  ToolLoom process such as the web UI is running, missing `workspace_dir`, bad
  `effort`, depth limit) before any work starts.
- `delegate_parallel` fails as a whole only for a bad request; otherwise check each
  task's `status`.

`effort` (`low` … `max`, or `default` for the provider's) sets the reasoning effort
and stays with the session for later turns; `low` keeps simple delegations cheap and
fast. `toolloom agent-server -e <level>` sets the server's default.

Subagents get an extra system prompt: work autonomously, finish with a short report
containing evidence, state plainly what wasn't done or verified, and end with the
`OUTCOME:` line described above.

**Claude Code** (the workspace is the folder Claude Code starts the server in):

```bash
claude mcp add toolloom -- uv run --project /path/to/ToolLoom toolloom agent-server
```

Delegations can run for minutes, so raise the client's MCP tool timeout if it cuts
calls off (in Claude Code, the `MCP_TOOL_TIMEOUT` environment variable, in ms).

**The API key.** A client starts the server in its own project folder, so the
server reads `.env` from that folder, from `~/.toolloom/.env` and, last, from the
ToolLoom checkout given to `--project`. The `.env` you made in the
[quick start](../README.md#quick-start) works from anywhere. You can also pass the key
in the client's config (`env = { COMMANDCODE_API_KEY = "…" }` for Codex, `-e KEY=…` for
`claude mcp add`). If the key is missing or wrong, `delegate` fails with
`code: auth` and a hint naming the variable.

**Codex** (`~/.codex/config.toml`):

```toml
[mcp_servers.toolloom]
command = "uv"
args = ["run", "--project", "/path/to/ToolLoom", "toolloom", "agent-server"]
tool_timeout_sec = 1800
```

Keep `tool_timeout_sec`. Codex's default is 60 seconds, so without it any delegation
that runs longer times out on the Codex side.

**ToolLoom itself.** Add the same server to `mcpServers` and the agent gets
subagents through Code Mode, as `mcp.toolloom.delegate(...)`:

```json
{"mcpServers": {"toolloom": {"command": "toolloom", "args": ["agent-server"], "timeout": 0}}}
```

`"timeout": 0` turns off ToolLoom's default 300 s limit for one call. The `python`
cell that calls `delegate` has its own limit (120 s by default), so the agent passes a
longer one, such as `timeout=1800`. The server's instructions tell it to. Stopping the
parent's turn cancels a running `delegate`: the subagent's turn stops and its
transcript records the interrupted call. One server is shared by every session, and
each call carries the calling session's folder (see
[Tools and Code Mode](architecture.md#tools-and-code-mode)), so a delegation works
where the caller does without passing `workspace_dir`.

**Limits.** Each agent server exports `TOOLLOOM_DEPTH` + 1 to everything it starts.
A server at `TOOLLOOM_MAX_DEPTH` (default 2) refuses `delegate`, so nesting can't
run away. Parallel delegations in the same folder can edit the same files: give each
its own folder (for example a `git worktree`) or keep them read-only.
