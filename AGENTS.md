# ToolLoom — agent instructions

ToolLoom is a small, modular coding-agent harness whose backbone is **skills and
Python**: the agent works by running Python in a persistent kernel and by using,
creating and sharing skills. MCP servers cover what's left. Read `README.md` and
`docs/architecture.md` for the architecture. Keep it small: the value is in the few
ideas below, not in features.

## Design rules

1. **Layers stay separate.** `toolloom/llm` (gateway) never imports from `core`,
   `tools` or `interfaces`. `core` never imports from `interfaces`. Wire formats
   (OpenAI/Anthropic/provider JSON) live only in the provider adapters
   (`llm/openai.py`, `llm/anthropic.py`, `llm/commandcode.py`, `llm/bedrock.py`, one
   module per API).
2. **MCP is the only tool path.** The agent loop calls tools exclusively through
   `ToolHub` → MCP `ClientSession.call_tool`. Built-in tools are an MCP server
   (`tools/builtin.py`). Never add a native/in-loop tool.
3. **Skills and Python are the backbone.** A new capability should be a kernel helper
   or a skill, not a new MCP tool. Four built-in tools: read, write, edit, python.
   Skills are first-class in the kernel (`skills()`, `skill(name)`), and images reach
   the model through `read` and `show()`.
4. **Code Mode by default** for external MCP servers: expose them as
   `mcp.<server>.<tool>()` in the kernel, not as model tools.
5. **No toggles or approval gates by default.** Skills and toolbox modules are
   discovered and usable immediately. Optional confirmation is an interface concern
   (`Approver` hook), never baked into the core.
6. **Interfaces are thin.** They consume `Runtime` and the plain-dict event stream.
   Anything an interface needs that isn't in the events belongs in `core`.
7. **The transcript is the truth.** Sessions are append-only JSONL. Never invent a
   tool result; every tool call gets exactly one recorded result (interrupted calls
   get an explicit error result).
8. Keep cheap, invisible protections: localhost binding, Host/Origin checks on the
   web server, API-key redaction in provider errors.

## Workflow

- `toolloom/tools/_kernel_child.py` stays standalone (stdlib only, no toolloom
  imports): the kernel can run under a project's own interpreter.
- `uv run pytest -q` and `uv run ruff check .` must pass. Tests run offline with
  `FakeProvider`, real in-memory MCP sessions and a real kernel.
- Add a test with every behaviour change. Live API checks need a user-supplied
  key in `.env`; keep them to a few small calls.
