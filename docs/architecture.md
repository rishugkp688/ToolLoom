# Architecture

ToolLoom's backbone is skills and Python: the agent works through a persistent Python
kernel and through skills, and MCP servers cover the rest. This page explains the
machinery underneath; [Skills and Python](skills-and-python.md) covers what the agent
can do with it.

The code is four packages stacked on top of each other. Each one only talks to the
layer below it, and the boundaries are enforced by convention and review (see the
design rules in [AGENTS.md](../AGENTS.md)).

```mermaid
flowchart TB
    subgraph interfaces["interfaces/"]
        CLI["cli.py<br/>terminal REPL"]
        WEB["web/server.py<br/>FastAPI + vanilla JS"]
        SUB["mcp_agent.py<br/>subagent MCP server"]
    end
    subgraph core["core/"]
        RT["runtime.py<br/>wires everything per session"]
        AG["agent.py<br/>the loop"]
        CTX["context.py<br/>spill · prune · compact"]
        SES["session.py<br/>append-only JSONL"]
        PR["prompt.py<br/>system prompt"]
    end
    subgraph tools["tools/"]
        HUB["hub.py<br/>MCP client sessions"]
        BI["builtin.py<br/>workspace MCP server"]
        K["kernel.py<br/>persistent Python<br/>skills · show() · mcp"]
        EXT["external MCP servers<br/>stdio · HTTP · SSE"]
    end
    subgraph llm["llm/"]
        GW["gateway.py<br/>provider:model routing"]
        OA["openai.py"]
        AN["anthropic.py"]
        CC["commandcode.py"]
        BR["bedrock.py"]
    end
    CLI --> RT
    WEB --> RT
    SUB --> RT
    RT --> AG
    AG --> CTX
    AG --> SES
    AG --> PR
    AG --> HUB
    AG --> GW
    HUB --> BI
    HUB --> EXT
    BI --> K
    K -. "mcp.server.tool() calls" .-> HUB
    GW --> OA
    GW --> AN
    GW --> CC
    GW --> BR
    CC --> OA
    CC --> AN
```

| Package | Knows about | Never imports |
| --- | --- | --- |
| `llm/` | HTTP, provider wire formats | `core`, `tools`, `interfaces` |
| `tools/` | MCP, the Python kernel | `core`, `interfaces` |
| `core/` | `llm` types, `tools` hub, sessions | `interfaces` |
| `interfaces/` | `core.Runtime` and the event stream | wire formats |

Provider JSON shapes appear only in the adapters: `llm/openai.py`,
`llm/anthropic.py`, `llm/commandcode.py`, which routes each Command Code model to
one of those two, and `llm/bedrock.py`, which sends Claude models the Anthropic
Messages body over `InvokeModelWithResponseStream` and every other model
`ConverseStream`. Everything above the gateway speaks the neutral types in
`llm/types.py`: `Message`, `Image`, `ToolCall`, `ToolSpec`, `Usage`, `ModelCaps`
(what a model accepts, such as its reasoning-effort levels) and the stream events
`TextDelta`, `ReasoningDelta`, `ToolCallDelta` and `Completion`. User and tool
messages can carry `images`, each a media type plus base64 data. An assistant
message can also carry `raw`: provider data an adapter must send back unchanged,
such as Claude's signed thinking blocks. Only the adapter that wrote it reads it.

## What happens during a turn

`Agent.run(text)` in `core/agent.py` is an async generator. It appends the user
message to the session, then loops up to `max_steps` times:

```mermaid
sequenceDiagram
    participant I as Interface
    participant A as Agent
    participant C as ContextManager
    participant G as Gateway
    participant H as ToolHub
    participant S as MCP server
    I->>A: run("fix the tests")
    loop each step
        A->>A: deliver queued steering messages
        A->>C: prune / compact if near the limit
        A->>G: stream(system, view, tool specs)
        G-->>A: text, reasoning and tool-call deltas
        G-->>A: Completion (message, usage, stop reason)
        alt no tool calls
            A-->>I: done
        else tool calls
            loop each call, in order
                A->>H: call(name, arguments)
                H->>S: MCP call_tool
                S-->>H: result
                H-->>A: text + is_error
                A->>C: spill if too large
            end
        end
    end
```

Details worth knowing:

- **Every tool call gets exactly one recorded result.** If the user interrupts while
  tools are pending, or the interface stops reading the event stream mid-batch, each
  pending call is recorded with an explicit `[interrupted by the user]` error (or
  `[not run: internal error (…)]` if a bug in ToolLoom ends the turn). If the process
  dies mid-call, loading the session to continue it adds
  `[interrupted: no result was recorded]` results, so the transcript stays valid for
  every provider.
- **Interrupts reach the tool.** The MCP client doesn't tell a server when its caller
  gives up, so when a turn is stopped mid-call `ToolHub` sends MCP's
  `notifications/cancelled` for that request. The server cancels the handler: the
  `python` tool interrupts its cell, and an `agent-server` stops the subagent's turn.
  Without it the cell would keep running and the next `python` call would wait for it.
- **Steering.** `Agent.steer(text)` queues a user message and returns `True`. It's
  delivered at the start of the next step, never in the middle of tool calls. It
  returns `False` (nothing queued) when no turn is running or the turn is past its
  last steering check (finishing, waiting for its title, failed, or writing the
  step-limit report); the caller then starts a new turn with the text. Steering
  accepted before an error or the step limit is still recorded, and steering left by
  a stopped turn is recorded before the next user message.
- **Output limit.** If a reply is cut off by the output token limit, the agent asks
  the model to continue, up to `auto_continue` times (default 2).
- **Step limit.** After `max_steps` model calls, the agent makes one more call that
  asks for a progress report (done, remaining, how to continue). Any tool call in that
  reply is recorded as not run, and the turn ends with `max_steps`.
- **Context overflow.** If the provider rejects the request as too long, the agent
  compacts once and retries. A rate limit (429) is never mistaken for one, even when
  its message mentions tokens.
- **Approval.** `Agent.approve` is an optional async hook that returns `True` to run
  a call. The core never asks for confirmation itself; the CLI's `--confirm` flag is
  one implementation of this hook.
- **Titles.** On the first turn, a short title is generated in parallel with the
  reply and saved to the session when the turn ends.

## The event stream

The agent yields plain dicts. They are the entire contract between the core and an
interface; the web server forwards them as Server-Sent Events unchanged.

| Event | Fields | Meaning |
| --- | --- | --- |
| `user` | `content`, `images`, `steered?` | A user message entered the transcript |
| `text_delta` | `text` | Streamed reply text |
| `reasoning_delta` | `text` | Streamed reasoning, for models that expose it |
| `tool_call_delta` | `id`, `name` | The model started writing a tool call |
| `assistant` | `message`, `context_tokens`, `context_window` | A complete assistant message |
| `tool_start` | `id`, `name`, `arguments` | A tool call is about to run |
| `tool_result` | `id`, `name`, `content`, `images`, `is_error`, `duration_ms` | Its result; `images` are `{"media_type", "data"}` dicts |
| `compaction` | `summary`, `auto` | Older history was summarised |
| `checkpoint` | `turn`, `commit`, `files` | The turn ended and its files were snapshotted; `files` are the paths it changed (see [Undo and rewind](#undo-and-rewind)) |
| `notice` | `text` | Something the user should know, such as pruning |
| `error` | `message`, `code`, `http_status`, `retryable` | The turn failed. `code` classifies a failed model call: `auth`, `rate_limit`, `not_found`, `context_overflow`, `server`, `connection`, `bad_request` or `provider` |
| `title` | `title` | The session got an AI title |
| `done` | `stop_reason` | The turn ended: `end_turn`, `max_steps`, `error`, `interrupted`… |

A minimal interface:

```python
from toolloom.config import load_config
from toolloom.core.runtime import Runtime

runtime = Runtime(load_config())
live = await runtime.open(workspace="/path/to/project")
async for event in live.run("explain this repo"):
    if event["type"] == "text_delta":
        print(event["text"], end="")
await runtime.aclose()
```

## Runtime and sessions

`core/runtime.py` is the only module interfaces talk to. `Runtime.open()` returns an
`AgentSession` that bundles:

- the session transcript,
- its **own** Python kernel and built-in workspace MCP server (connected over an
  in-memory MCP transport),
- a `ToolHub` with the external MCP servers attached. External servers are started
  once and **shared** by every session, keyed by their configuration,
- an `Agent` wired to the gateway and to a system prompt that is rebuilt on every
  step, so new skills, toolbox modules and installed programs show up immediately.

Sessions live in `~/.toolloom/sessions/` as append-only JSONL, one entry per line:

```json
{"type": "message", "id": "a91f…", "parent": "77c2…", "turn": true, "message": {"role": "user", "content": "..."}}
{"type": "compaction", "id": "c03d…", "parent": "a91f…", "summary": "## Goal ...", "keep": "5e1a…"}
{"type": "prune", "ids": ["19b0…", "2f4c…"]}
{"type": "head", "to": "77c2…", "reason": "rewind"}
{"type": "checkpoint", "turn": "a91f…", "phase": "before", "commit": "bfd3…"}
```

Nothing is ever rewritten. A session is a tree: each message or compaction names the
node it continues (`parent`), and `Session.messages` is the **active branch**, from
the first message to the head. A rewind appends a `head` entry that moves the head
back; the messages after it stay in the file on a branch that is no longer active.
Compaction is a node too, so it only applies on the branch that contains it, and
`keep` names the first message it kept. Pruning names message ids. When a session
loads, the active branch's positions are rebuilt (`compaction.first_kept`, `pruned`),
so the context manager works on a plain list. Files written before sessions were
trees have no ids; they load as one branch. A sidecar
`<id>.meta.json` holds the title, workspace, model and timestamps for fast listing.

Several processes can share the store. For example, the web UI can show a session that
a subagent server started by Codex is running. The process running a turn holds an
exclusive lock on `<id>.lock`, and the OS releases it if that process dies (`flock` on
POSIX, an `msvcrt` byte-range lock on Windows). Only the lock holder repairs a
transcript after a crash (closing unanswered tool calls with an interrupted result),
at the start of each turn or compaction; opening or refreshing a session never writes
it. Taking the lock retries for about 200 ms before reporting the session busy. Any
other process opens the session read-only: it refuses to run, steer or delete the
session (`SessionBusy`), and it reloads its copy once the file has grown. The web UI polls such a session
until the run ends.

## Undo and rewind

ToolLoom has no approval prompts, so it makes the agent's work cheap to take back.
There are two parts: the session tree above, for the conversation, and **file
checkpoints** (`core/checkpoints.py`), for the workspace.

**Checkpoints.** Each workspace gets a shadow git repository in
`~/.toolloom/checkpoints/<hash>.git` whose work tree is the workspace. It never
touches the project's own `.git` and works in folders that aren't repositories. The
agent snapshots the **whole workspace** at the start and at the end of every turn,
because most changes come from `python`, `sh()` and scripts, not only from `write` and
`edit`. The "before" snapshot is taken while the model writes its first reply, and
always finishes before the first tool runs. Both snapshots are recorded in the session
(`checkpoint` entries), and the turn ends with a `checkpoint` event listing the files
it changed. A snapshot respects `.gitignore`, skips `.git`, virtualenvs,
`node_modules`, caches and `.toolloom/outputs`, and leaves out symlinks, files over
10 MB and OneDrive "online-only" files (reading those would download them). With more
than 20,000 files, or without `git`, checkpoints switch off for that workspace with
a notice. Turn them off everywhere with `"checkpoints": false`.

**Restoring is per file.** Undoing a turn puts back only the paths the agent changed
during it (between its "before" and "after" snapshots), not the whole tree, so your
own edits and other sessions' work on other files survive. Before anything is
written, ToolLoom snapshots the current state, so a restore can itself be undone, and
it previews each path (`restore`, `create` or `delete`) plus any **drift**: files
also edited outside ToolLoom since the agent last changed them, whose edits a restore
would lose. A turn that was interrupted has no "after" snapshot; the next turn's start
(or the current state) stands in. Restores are refused while a turn runs in this
session, or in any session working in the same folder, in this process or another
one. Planning, putting files back and the snapshots around it happen under one
workspace lock, so no turn's tools run in between. Passing the preview's `changes`
back as `expect` (the CLI and web UI do) refuses the restore if the files changed
since you looked.

A restore never makes things worse than leaving a file alone:

- It never deletes through a link or junction, and never removes a folder that still
  holds other files (git's own checkout would). It lists what it skipped in `failed`.
- A file that existed at the target but wasn't snapshotted (ignored at the time, over
  the size limit, online-only or locked; each snapshot records the ones it skipped)
  is neither deleted nor overwritten with an older copy. It's left as it is, with a
  warning. The same goes for a file that can't be snapshotted *now* (it grew past the
  limit, or another program has it locked): a skipped file is dropped from the
  snapshot rather than kept at an old copy, so a restore never overwrites it.
- A file that isn't in the target snapshot counts as one the agent created (or moved
  there) and is deleted, unless a `.gitignore` changed in between and the file is
  older than the target: then it was probably just ignored at the time, and is kept.
- An undo whose files are all already back (you reverted them by hand) still marks
  the turn undone, so the next undo goes further back. An undo where some paths
  failed leaves the turn not undone, so the next undo retries the rest.
- Git runs without the system or global config, hooks or fsmonitor, and with every
  attribute that changes bytes unset, so a workspace's `.gitattributes` (say
  `eol=crlf`, or LFS filters) can't alter what comes back.
- A failed snapshot, such as a lock held too long, skips that one checkpoint and says
  so. Checkpoints only switch off for good without `git` or over the file limit.

Changes are attributed by time: whatever changed between a turn's start and end
counts as that turn's, including a `bg()` job's output or another session's work
in the same folder. A checkpoint records when another session was running a turn
there, and undoing that turn warns about it.

`AgentSession` methods (the CLI's commands and the web API call these):

- `undo(preview=False)` puts back the files of the latest turn not yet undone. The
  conversation stays, and a note tells the model which files were put back.
- `redo(preview=False)` re-applies the latest undo, as long as no turn has run since.
- `rewind(turn_id, conversation=True, files=True, preview=False)` goes back to just
  before one of your messages (`turns()` lists them; only messages that started a turn
  qualify, so a tool call is never separated from its result). It returns that
  message's text and images so it can be edited and sent again. The CLI and web UI
  re-attach those images to the next message you send (the web API's `/messages`
  accepts `{"media_type", "data"}` images as well as workspace paths).

Notes to the model are recorded as user messages marked `"note": true`. Interfaces
show them as notices, not as your messages.

**What can't be undone.** Anything outside the workspace's tracked files: pushes and
other network effects, databases, ignored folders (a `.venv` changed by
`pip install`), files outside the workspace, and the **kernel's memory**. A rewind
keeps the kernel running, and the note tells the model its variables, imports and
`bg()` jobs may come from the part of the conversation that was set aside. Restart it
(`/restart` in the web UI) for a clean slate.

## Context management

`core/context.py` keeps long sessions inside the model's window in three layers,
cheapest first:

1. **Spill.** A tool output over `max_tool_output_chars` (30,000) is saved to
   `.toolloom/outputs/` in the workspace. The transcript keeps its head and tail plus
   the file path, so the model can page through the rest with `read`.
2. **Prune.** Past `prune_at` (55%) of the window, old tool outputs outside the most
   recent ~40k tokens are replaced by a one-line stub. Pruning is recorded in the
   session, so the prompt prefix stays stable and cacheable.
3. **Compact.** Past `compact_at` (80%), everything before the recent tail (25% of
   the window) is summarised by the model into a hand-off note with fixed sections:
   goal, progress, files, key facts, open issues and next steps. When the newest
   message alone is bigger than that tail (a large paste or tool result), everything
   before it is summarised instead. The cut always falls on a user or assistant
   message, so a tool call is never separated from its result.

Token counts are estimated at about four characters per token plus about 1,600 tokens
per image, then continuously corrected using the prompt token counts the provider
actually reports. Pruning a tool result also drops its images from what the model
sees; the transcript keeps them.

## Tools and Code Mode

`tools/hub.py` holds one MCP `ClientSession` per server and exposes each server in
one of two modes:

- **direct**: the server's tools are sent to the model as function-calling tools.
  The built-in workspace server is direct with unprefixed names (`read`, `write`,
  `edit`, `python`). Other direct servers are named `server__tool`.
- **code** (the default for external servers): the tools are not sent to the model.
  They become `mcp.<server>.<tool>(...)` functions in the kernel (arguments by
  position in signature order, or by name), and Python-style signatures for them are written into the system prompt. Tool and
  argument names that aren't valid Python identifiers are shown with underscores
  (`max-results` becomes `max_results`) and mapped back before the call.

Sessions with identical MCP server settings share a connection. A different
transport, set of headers or call timeout gets its own connection. Each session's
`ToolHub` adds that session's workspace to every `tools/call` as `_meta["toolloom/workspace"]`.
Servers that don't know the key ignore it; `toolloom agent-server` uses it as the
default folder for a delegation.

A Code Mode call travels from the kernel back through the host:

```mermaid
sequenceDiagram
    participant M as Model
    participant B as python tool
    participant K as Kernel process
    participant H as ToolHub
    participant X as External MCP server
    M->>B: python("issues = mcp.github.list_issues(...)")
    B->>K: exec
    K->>H: call github.list_issues (over the kernel pipe)
    H->>X: MCP call_tool
    X-->>H: result
    H-->>K: parsed value
    K-->>B: printed output only
    B-->>M: tool result
```

## Images

Images enter in four places and leave through the provider adapters:

- `read` on an image file returns MCP image content (`tools/builtin.py`).
- `show()` in the kernel collects images during a cell; the kernel sends them back in
  its `done` message and the `python` tool returns them as MCP image content.
- MCP servers return image content directly. `ToolHub` turns it into `Image` objects
  on the tool result, and in Code Mode passes it to Python as
  `{"result": ..., "images": [...]}`.
- Interfaces pass images to `run(text, images)` or `steer(text, images)`.

The adapters translate them. Anthropic accepts images inside `tool_result` blocks.
Chat Completions doesn't, so `llm/openai.py` sends a tool batch's images in a user
message right after the tool results. ToolLoom accepts PNG, JPEG, GIF and WebP
images up to 3.75 MB each. File attachments and `show()` report errors for
unsupported images. For external MCP results the hub omits the image and adds a
text note to the tool output.

## The Python kernel

`tools/kernel.py` (host side) starts `tools/_kernel_child.py` as a child process in
its own process group, and they exchange newline-delimited JSON over its original
stdin and stdout. User code never sees those pipes: file descriptors 1 and 2 point
at a per-cell capture file, so `print` and subprocess output are both captured.

- State persists between cells. The last expression of a cell is echoed, as in a
  notebook, and top-level `await` works.
- Helpers in the namespace: `sh()`, `bg()`/`jobs()`, `skills()`, `skill()`,
  `save_skill()`, `show()`, `mcp`, `ToolError` and `ROOT`. The runtime passes the
  skill folders in `TOOLLOOM_SKILL_DIRS`, so `skills()` finds the same skills as the
  system prompt.
- `_kernel_child.py` imports only the standard library, because it may run under a
  different interpreter than ToolLoom (the `python` setting).
- `.toolloom/tools/` (project) and `~/.toolloom/tools/` (global) are on `sys.path`,
  so saved helper modules are importable.
- `sh()` and `bg()` run each command in its own process group, so a timeout, an
  interrupt or `.stop()` ends everything the command started, not just the shell.
  On POSIX, while a command runs it leaves a marker naming the group in the kernel's
  temporary folder, so the host can kill that group too when it kills the kernel
  (markers of finished jobs are dropped). On Windows `taskkill /T` on the kernel
  ends its process tree, so no markers are kept.
- A cell timeout interrupts the cell like a stop, so the kernel keeps its state and
  `bg()` jobs; only a cell that ignores the interrupt gets the kernel killed with
  everything it started (the result says which happened). Interrupting a turn sends SIGINT (Ctrl-Break on Windows) to the kernel process only, so
  its state and any `bg()` jobs survive, and kills the kernel only if the cell
  doesn't stop within a few seconds. An interrupt during an `mcp.<server>.<tool>()`
  call answers the pending call with an `interrupted` error, so the kernel survives;
  an interrupt that arrives between cells is ignored. The kernel holds its lock until the interrupt
  has finished, so the next cell never shares the pipe with a cell that is still
  unwinding.

## The web server

`interfaces/web/server.py` is a FastAPI app around the same `Runtime`. A turn runs as
a background task that records events in a per-session buffer, and
`GET /api/sessions/{id}/stream?after=N` replays and follows that buffer as SSE. That
is why a run keeps going when you close the tab, and why reconnecting picks up where
you left off. Posting a message while a run is active steers it instead of starting
a new one; if the run is already ending, the message becomes the next turn. A
finished run's buffer is dropped a minute after nobody is attached. A session that another process is running, such as a subagent server
started by Codex, has no buffer here. The UI shows it as running, re-reads it every
two seconds until the run ends, and gets a 409 if it tries to send, steer, delete or change
it (see [Runtime and sessions](#runtime-and-sessions)). The frontend in `static/` is plain ES modules with no
build step. `/api/models` returns `backend:model` ids, and the UI stores model
preferences in that form. `POST …/model` sets the model and answers with a `warning`
(else `null`) when its backend lists models but not that one; it still switches,
since some backends serve ids they don't list. `GET /api/sessions/{id}/turns` lists the messages a rewind
can go back to, and `POST …/rewind` (`turn`, `conversation`, `files`), `…/undo` and
`…/redo` call the [`AgentSession` methods](#undo-and-rewind). Each takes `preview` and
`expect`, and answers 409 while the session or its workspace is busy and 422 when
there is nothing to do.

## Tests

`tests/` runs offline. `llm/fake.py`'s `FakeProvider` replays scripted replies,
while the MCP sessions (in-memory) and the Python kernel are real. Provider adapters
are tested against recorded wire payloads through a mocked HTTP transport.
