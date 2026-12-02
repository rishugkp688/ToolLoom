<img src="docs/images/logo.svg" alt="" width="72" height="72">

# ToolLoom

A small, hackable coding-agent harness, in the spirit of Claude Code and Codex, built
around one idea taken all the way: **skills and Python are the backbone.** The agent
gets work done by running Python and by using, writing and sharing skills. MCP
servers cover the rest.

![ToolLoom web UI: the agent fixes a failing test, showing its tool calls and the diff of its edit](docs/images/chat-dark.png)

The agent has four built-in tools, `read`, `write`, `edit` and `python`, served by an
ordinary MCP server. `python` is a persistent kernel, and everything else is built on
it:

```python
sh("pytest -q")                         # shell commands
web = bg("npm run dev"); web.wait_for("ready")   # long-running processes
s = skill("release-notes")              # skills: instructions plus scripts
print(s.instructions)
s.run("scripts/changes.py", "--since", "v1.2")
show("screenshot.png")                  # let the model see an image
mcp.github.create_issue(owner="me", repo="app", title="...")   # any MCP server
save_skill("deploy", "Deploy the app", "...")   # remember how, for next time
```

When the agent needs a capability it doesn't have, it writes it in Python on the
spot, and it saves what worked as a skill so the next session starts with it.

## Why it's built this way

- **Python instead of a pile of tools.** A persistent kernel replaces a shell tool,
  a grep tool, a fetch tool and the rest. The model chains many steps in one cell,
  and receives the cell's output, including its final expression and any images it shows.
- **Skills are first-class.** Any `SKILL.md` folder in `.toolloom/skills/` or
  `.claude/skills/` (in the project or your home folder) is listed for the agent and
  usable from Python with `skill(name)`: read its instructions, run its scripts, or
  import its code into the kernel. The agent checks skills before anything else and
  writes new ones with `save_skill()`. Existing Claude skills work unchanged. No
  toggles and no approval screens.
- **The agent can see.** `read` on a PNG, JPEG, GIF or WebP file shows the model the
  image, `show()` displays screenshots, charts or diagrams made in Python, images from
  MCP servers come through, and images you attach go straight to the model.
- **Code Mode for MCP servers.** External servers aren't dumped into the model's tool
  list. They become Python functions, documented in the system prompt, so ten tool
  calls cost one round trip.
- **Everything is MCP underneath.** There are no native tools in the loop. The
  built-in tools live in `toolloom/tools/builtin.py`, a normal MCP server you can
  also hand to any other MCP client.
- **Long sessions stay healthy.** Large outputs spill to files, old tool outputs are
  pruned, and history is compacted into a structured hand-off note near the context
  limit. All of it is calibrated against the provider's real token counts, with
  automatic recovery from context-overflow errors.
- **Usable as a subagent.** `toolloom agent-server` lets Claude Code, Codex or
  ToolLoom itself delegate tasks to a cheaper model. Each delegation returns a short
  report plus a structured outcome: its status, the files it changed, the checks it
  ran (each traceable to its output), and on failure an error code with the next step
  ([details](docs/extending.md#toolloom-as-a-subagent)).
- **Swappable layers.** The LLM gateway, the agent core and the interfaces are
  separate packages. The CLI and the web UI are both thin clients of the same
  `Runtime`.

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rishugkp688/ToolLoom.git
cd ToolLoom
uv sync
cp .env.example .env          # add COMMANDCODE_API_KEY, or configure another provider

uv run toolloom               # interactive terminal session in the current folder
uv run toolloom -p "make the tests pass"     # one-shot; exits 1 if the run fails
uv run toolloom web           # web UI at http://127.0.0.1:8000
uv run toolloom agent-server  # subagent MCP server for Claude Code, Codex or ToolLoom
uv run toolloom mcp-server    # the four built-in tools as a plain MCP server
```

To install it as a command available everywhere:

```bash
uv tool install "toolloom[web] @ git+https://github.com/rishugkp688/ToolLoom"
```

ToolLoom works with any OpenAI-compatible endpoint (Ollama, LM Studio, vLLM,
OpenRouter…), with Anthropic's Messages API and with Amazon Bedrock
(`uv sync --extra bedrock`, then `uv run toolloom -b bedrock`). It always shows which
backend served a reply. It runs on Linux, macOS and Windows. See
[docs/configuration.md](docs/configuration.md).

## Terminal

| Flag | What it does |
| --- | --- |
| `-C <dir>` | Work in another folder (default: the current one) |
| `-m <model>` | Pick a model; `provider:model` picks a provider too, e.g. `ollama:qwen3:8b` |
| `-b <backend>` | Backend for bare model ids, e.g. `bedrock` (and its default model if `-m` isn't given) |
| `-e <level>` | Reasoning effort: `low`, `medium`, `high`, `xhigh`, `max` or `default` |
| `-p "<prompt>"` | Run one prompt and exit. A provider error or an unfinished turn (such as hitting the step limit) exits with status 1 |
| `-i <image>` | Attach an image to the `-p` prompt (repeatable) |
| `-c` | Continue the most recent session in this folder |
| `-r <id>` | Resume a session by id |
| `--confirm` | Ask before each tool call except `read` |

In the REPL: `/help`, `/new`, `/sessions`, `/resume <id>`, `/model [id]`, `/models [backend]`, `/backend [name]`,
`/effort [level]`, `/compact [focus]`, `/undo`, `/redo`, `/rewind [n]`, `/tools`, `/skills`, `/exit`.
End a line with `\` to continue it. Ctrl-C stops a running turn.

**Undo and rewind.** The agent works without approval prompts, so everything it does
can be taken back. Each turn is checkpointed, including changes made from `python`,
`sh()` and scripts, not only `write`/`edit`. `/undo` puts back the files the last
turn changed and tells the model. `/rewind` goes back to before one of your messages
(conversation, files, or both) and puts that message back at the prompt to edit,
with its images re-attached to the next send. See
[Undo and rewind](docs/architecture.md#undo-and-rewind) for what can't be undone.

## Web UI

![The inspector panel showing the files the agent changed in this session](docs/images/inspector-light.png)

`toolloom web` serves a no-build vanilla-JS interface on `127.0.0.1`.
Use `toolloom web -C /path/to/project -m provider:model -e high` to set the
server defaults. The browser also remembers your recent workspace and model.

- Streaming replies with collapsible reasoning, and tool calls shown in order with
  diffs for edits, terminal output for commands and chips for Code Mode calls.
- Send a message while the agent is working to **steer** it; the message is
  delivered before its next step. Runs keep going if you close the tab.
- **Rewind** from any of your messages, and `/undo` or `/redo` a turn's file
  changes, with a preview of the files that will change.
- Sessions that a subagent server is running (for Codex or Claude Code) show up live
  too, read-only until they finish.
- An inspector with the session's changes and the git working tree, a file explorer
  (tool caches such as `__pycache__` and `.pytest_cache` are hidden),
  context-window usage, and the connected MCP servers, skills and toolbox.
- `Ctrl/⌘ K` command palette, `/` commands, `@file` mentions, drag-and-drop
  attachments (attached images go straight to the model, and images the agent looks
  at appear in its tool calls), a searchable model picker and a reasoning-effort
  picker next to it.
- Settings for MCP servers (including importing Claude Desktop JSON), skills
  (install from a zip, a `SKILL.md` or a GitHub URL; create, edit, delete), and the
  system prompt, with a preview of the full assembled prompt.
- Light and dark themes, AI-generated session titles, and a layout that works on
  phones.

## Documentation

- [Architecture](docs/architecture.md): the layers, what happens during a turn, the
  event stream, sessions, context management and the kernel.
- [Configuration](docs/configuration.md): providers and models, MCP servers,
  environment variables and where data is stored.
- [Skills and Python](docs/skills-and-python.md): the kernel helpers, skills, images
  and the toolbox, with examples.
- [Extending ToolLoom](docs/extending.md): adding an MCP server, a provider or an
  interface, and using ToolLoom as a subagent from Claude Code, Codex or itself.
- [Safety model](docs/safety.md): what ToolLoom protects against and what it
  deliberately doesn't.

## Project layout

```
toolloom/
  llm/          LLM gateway: neutral types, one adapter per API (OpenAI, Anthropic, Command Code, Bedrock), routing
  tools/        the built-in MCP server, the Python kernel (with skill and image helpers), the MCP hub
  core/         the agent loop, context management, sessions, system prompt, runtime
  interfaces/   the terminal REPL, the web UI and the subagent MCP server
tests/          offline tests: fake provider, real MCP sessions, real kernel
docs/           the documentation above
```

## Development

```bash
uv run pytest -q        # offline: fake provider, real in-memory MCP sessions, real kernel
uv run ruff check .
```

Every behaviour change comes with a test. [AGENTS.md](AGENTS.md) lists the design rules
that keep the project small; read it before sending a change.

## License

[MIT](LICENSE)
