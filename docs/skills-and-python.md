# Skills and Python

Skills and Python are the backbone of ToolLoom. The agent has four tools, and one of
them, `python`, is a persistent kernel that does almost everything: shell commands,
background processes, network calls, MCP servers, images and skills. Skills are how
the agent remembers *how* to do things between sessions.

When something needs a new capability, it should be a skill or a kernel helper, not
a new tool. That rule keeps the tool list short and the system prompt small, and the
model composes many steps in a single Python cell.

## The kernel

Each session has its own Python process. Variables, imports and functions survive
between calls, like notebook cells, and the last expression of a cell is echoed. Top-
level `await` works. The kernel runs in the workspace folder, so relative paths are
relative to the project.

These names are always available:

| Name | What it does |
| --- | --- |
| `sh(cmd, timeout=None, quiet=False, cwd=None)` | Run a shell command, print its combined output, return a result with `.code`, `.out` and `.ok`. On timeout it kills the command and everything it started and returns a failed result with the output so far |
| `bg(cmd, name=None, cwd=None)` | Start a long-running process, logged to `.toolloom/bg/<name>.log` (a name with capitals, odd characters or a Windows device name gets a short hash suffix, so two jobs never share a log); returns a handle with `.tail(n)`, `.wait_for(text, timeout)`, `.stop()` (ends the command and everything it started) and `.alive` |
| `jobs()` | Every background process started in this kernel |
| `skills()` | Every skill available here, highest priority first |
| `skill(name)` | One skill, as a `Skill` object (see below) |
| `save_skill(name, description, instructions, files=None, scope="global")` | Create or update a skill |
| `show(*items)` | Show images to the model along with the cell's output |
| `mcp.<server>.<tool>(...)` | Call a tool on an external MCP server (Code Mode); arguments by position (signature order) or by name |
| `ToolError` | Raised when an MCP call fails |
| `ROOT` | The workspace folder |

A cell has a timeout (120 seconds unless the model asks for more). When a cell times
out it is interrupted like a stop: the kernel keeps its state and its `bg()` jobs.
Only a cell that ignores the interrupt gets the kernel restarted (state lost,
background jobs stopped), and the result says which happened. Interrupting a turn stops the cell (it gets a `KeyboardInterrupt`)
but keeps the kernel's state and its `bg()` jobs, so the next cell runs at once.
An `mcp.<server>.<tool>()` call the cell was waiting on is cancelled too. Run servers
and watchers with `bg()` instead of waiting on them.

The kernel uses the same Python as ToolLoom unless `python` in the
[configuration](configuration.md) points at another interpreter, such as a project's
`.venv/bin/python`. The system prompt names that interpreter and the command that
installs into it: `uv pip install --python <interpreter> <package>` when uv is on
`PATH`, otherwise `<interpreter> -m pip install <package>`. ToolLoom's own venv is
made by uv and has no pip, and a bare `uv pip install` (or `--system`) would install
into a different Python.

## Skills

A skill is a folder with a `SKILL.md` file: YAML front matter with a `name` and a
`description`, then instructions. It can hold any scripts, templates or reference
files the instructions use. The format is the same as Claude's skills, so existing
skills work unchanged.

```
release-notes/
  SKILL.md
  scripts/
    changes.py
  template.md
```

```markdown
---
name: release-notes
description: Write release notes from the git log since the last tag.
---

1. Run `scripts/changes.py --since <last tag>` to collect merged changes.
2. Group them into Features, Fixes and Internal, using template.md.
```

### Where skills come from

Skills are discovered in this order, and the first one with a given name wins:

1. `<project>/.toolloom/skills/`
2. `<project>/.claude/skills/`
3. `~/.toolloom/skills/`
4. `~/.claude/skills/`

Every skill's name, description and folder are listed in the system prompt. The
list is rebuilt on every step, so a skill created mid-session is usable on the next
step.

### Using a skill from Python

The system prompt tells the agent to check for a matching skill before anything
else. Using one looks like this:

```python
s = skill("release-notes")
print(s.instructions)              # the SKILL.md body, without the header
s.files()                          # ['SKILL.md', 'template.md', 'scripts/changes.py']
template = s.read("template.md")   # any file in the skill
r = s.run("scripts/changes.py", "--since", "v1.2")   # prints and returns the output
r.code, r.out
```

`Skill.run(script, *args, timeout=None, quiet=False)` runs `.py` files with the
kernel's Python, `.sh` with bash and `.js` with node, and executes anything else
directly. Arguments are passed as a list, never through a shell, so spaces and
quotes are safe. The script runs in the workspace and gets `SKILL_DIR` in its
environment. Paths that leave the skill folder are refused.

`Skill.load(path)` imports one of the skill's Python files into the kernel and
returns the module, so its functions and state live alongside the agent's own
variables:

```python
pdf = skill("pdf").load("lib/pdf_tools.py")
pages = pdf.extract_text("report.pdf")
```

### Creating skills

When the agent solves a kind of task that will come up again, the system prompt asks
it to save the approach as a skill:

```python
save_skill(
    "release-notes",
    "Write release notes from the git log since the last tag.",
    "1. Run scripts/changes.py --since <last tag> ...",
    files={"scripts/changes.py": "import subprocess, sys\n..."},
    scope="project",   # or "global" (the default): ~/.toolloom/skills
)
```

It returns the new `Skill`. Names are lowercase letters, digits and dashes.

You can also write skills by hand, or install them from the web UI's Settings → Skills
from a `.zip`, a single `SKILL.md`, or a GitHub URL (including a folder inside a
repository, such as `https://github.com/anthropics/skills/tree/main/skills/pdf`).
Installing never copies symlinks, so a skill can't pull in files from elsewhere on
your machine.

## Images

The model can see PNG, JPEG, GIF and WebP images, up to 3.75 MB each (Anthropic's
limit). Images reach it four ways:

- **`read` on an image file** returns the image itself.
- **`show()` in Python** attaches images to the cell's result. It accepts a file
  path, raw bytes, a PIL image, a matplotlib figure (or `pyplot` itself), or an MCP
  result that carries images, up to eight per cell:

  ```python
  import matplotlib.pyplot as plt
  plt.plot(latencies); plt.title("p95 latency")
  show(plt)

  sh("npx playwright screenshot http://localhost:3000 home.png")
  show("home.png")
  ```

- **MCP servers** that return images, such as a browser server's screenshot tool,
  come through in direct mode, and in Code Mode via `show(mcp.browser.screenshot())`.
- **You** can attach images: in the web UI with the paperclip or by dropping files,
  or with `toolloom -p "..." -i screenshot.png` in the terminal.

Every image is typed by its bytes, never by its file extension or the type an MCP
server claims: a `.png` that isn't really an image is refused when you attach it, and
an MCP image whose data isn't PNG, JPEG, GIF or WebP is dropped with a note. (Sent
with the wrong type, the provider would reject it on every later turn of the session.)

Images are saved in the session transcript and count toward the context window
(about 1,600 tokens each). Old ones are pruned along with old tool output. The model
you pick has to accept images: if it doesn't, the provider returns an error and the
turn stops with that error.

## The toolbox

For a plain Python helper that doesn't need instructions, save a module in
`.toolloom/tools/` (project) or `~/.toolloom/tools/` (global). Both folders are on
the kernel's `sys.path`, and the first line of each module's docstring is listed in
the system prompt, so the agent knows it can `import` it:

```python
# .toolloom/tools/jira.py
"""List unassigned issue keys from a Jira search response."""

def unassigned(response: dict) -> list[str]:
    return [issue["key"] for issue in response["issues"] if issue["fields"]["assignee"] is None]
```

For example, given a saved Jira search response with the `assignee` field,
run this in the kernel.

```python
import json
from pathlib import Path
from jira import unassigned

unassigned(json.loads(Path("issues.json").read_text(encoding="utf-8")))
```

New modules are importable on the next cell, even when you create the toolbox
folder mid-session. After editing an already imported module, use
`importlib.reload(module)` to load its changes.

Use a skill when the knowledge is *how to do a task* (steps, scripts, templates).
Use a toolbox module when it's *a function you call*. Files starting with `_` are
not listed.

## MCP servers, through Python

External MCP servers run in Code Mode by default: their tools become functions under
`mcp`, with Python-style signatures written into the system prompt. The model can
loop, filter and combine results in one cell. Printed output, the final expression
and images passed to `show()` enter the context.

```python
issues = mcp.github.list_issues(owner="me", repo="app", state="open")
stale = [i for i in issues if i["comments"] == 0]
print(len(stale), "stale issues:", [i["number"] for i in stale[:10]])
```

Argument names that aren't valid Python identifiers appear with underscores in the
signatures (`max-results` becomes `max_results`) and are mapped back for the server.
Results are parsed: structured content when the server provides it, otherwise JSON
when the text parses, otherwise the raw text. A failing call raises `ToolError`. If
the tool returned images, the result is `{"result": ..., "images": [...]}`, ready for
`show()`. See [configuration](configuration.md#mcp-servers) to add servers.

## What Python and skills can't do

They cover anything that can be done by running code and reading text or images. A
few things are deliberately out of scope:

- **Asking you a question mid-task.** The agent asks in its reply, which ends the
  turn. In the web UI you can steer a running turn by sending a message.
- **Streaming a cell's output.** A cell's output arrives when it finishes. Use
  `bg()` and `.tail()` to watch long jobs.
- **Isolation.** The kernel runs as you. See the [safety model](safety.md).
