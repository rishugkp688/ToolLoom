# Safety model

ToolLoom runs code as you, with your permissions, much like Claude Code in auto
mode. It is built for a developer working on their own machine and their own
projects. It is **not** a sandbox.

## What the agent can do

- Read and write any file your user account can, not only files in the workspace.
- Run any shell command or program, including installing packages.
- Reach the network.
- Use every MCP server you configured, with the credentials you gave it.

There are no permission toggles or approval screens by default. That's a deliberate
design choice: the agent's job is to finish the task, and per-call prompts mostly
train people to click "allow". The other half of that choice is **undo**: every turn
is checkpointed, so `/undo` and `/rewind` can put back the files it changed in the
workspace. They can't reverse a push, a database write or anything outside the
workspace (see [Undo and rewind](architecture.md#undo-and-rewind)), so a checkpoint
is a safety net, not a sandbox.

## What ToolLoom protects you from

These protections are always on because they cost nothing in daily use:

- **The web UI binds to `127.0.0.1` by default.** You can change the address with
  `--host`, `TOOLLOOM_HOST` or the `host` config setting. A non-loopback address
  produces a startup warning.
- **Requests from other websites are refused.** The server always checks the `Host`
  header against an allow-list (blocking DNS-rebinding attacks): the loopback names,
  the bound address (for `0.0.0.0`/`::`, the machine's name and addresses) and
  `allowed_hosts` from the global config or `TOOLLOOM_ALLOWED_HOSTS`, never from a
  project config. It checks the `Origin` header when present, and requires `application/json` for POST, PUT and
  PATCH requests. Request bodies are size-limited before they are read, and session
  ids are validated before they reach a file path.
- **Workspace files can't script the UI.** The web UI serves workspace files (image
  previews) with a sandboxing `Content-Security-Policy`, so an `.svg` or `.html` from
  a cloned repository can't run script on the UI's origin and drive the API. The UI
  itself runs under a strict `Content-Security-Policy`.
- **Chat can't load remote images.** Markdown images in replies, summaries and `.md`
  previews render only from the UI's own origin or `data:`; others show as a link, so
  injected text can't leak data through an image URL.
- **API keys are hidden in provider errors** before they reach the screen or the
  transcript.
- **Installed skills can't bring symlinks.** Installing a skill from a zip or a git
  URL drops symlinks and refuses paths that escape the skill folder, and only
  `https://`, `ssh://` and `git@` URLs are accepted.
- **Skill helpers stay inside the skill.** `skill(name).read()`, `.run()` and
  `.load()` refuse paths outside the skill's folder.
- **Every tool call gets a recorded result**, even when interrupted, so the
  transcript in `~/.toolloom/sessions/` is a complete record of what the agent did.

## Things to keep in mind

- **Projects can configure MCP servers.** A `.toolloom/config.json` in a project can
  define `mcpServers` with commands, and those servers start when you open a session
  in that project. Treat opening ToolLoom in a repository you cloned from someone
  else like running its build scripts, and check `.toolloom/config.json` first.
- **Projects can set environment variables.** A project's `.env` is read before
  yours and wins. One that sets `COMMANDCODE_BASE_URL` (or a `base_url` in its
  `.toolloom/config.json`) would send your API key to that address. Check a cloned
  repository's `.env` too.
- **Instruction files and skills are trusted.** `AGENTS.md`, `CLAUDE.md` and skill
  descriptions go into the system prompt, and the agent follows a skill's
  instructions and runs its scripts. Install skills only from sources you trust, as
  you would a package. Text in files the agent reads, web pages it fetches,
  images it looks at or tool results can still try to steer it (prompt injection).
- **Secrets in the environment are visible to the agent.** The kernel inherits your
  environment, including keys loaded from `.env`. If the agent prints them, they
  enter the transcript and are sent to the model provider.
- **Binding to other interfaces exposes code execution.** Anyone who can reach
  `toolloom web --host 0.0.0.0` can run code as you. Use an SSH tunnel instead.

## Options for more control

- `toolloom --confirm` asks before every tool call except `read`. It shows the full
  code or arguments (control characters stripped) and defaults to No for `python`;
  Ctrl-C at the prompt stops the turn. The terminal UI strips control characters
  from everything it prints, so file contents can't inject terminal escapes.
- Interfaces can pass an `approve` hook to `Runtime.open()` to implement their own
  policy, for example allowing only reads and edits inside the workspace.
- For real isolation, run ToolLoom inside a container, VM or dev container, with only
  the project mounted and only the credentials it needs.
