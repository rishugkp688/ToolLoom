// Settings modal: General · MCP servers · Skills · Shortcuts.
import { h, ico, modal, prefs, toast, confirmDialog, modKey } from "./util.js";
import { icon } from "./icons.js";
import { get, post, del, q, fileToBase64 } from "./api.js";
import { renderMarkdown } from "./markdown.js";

const NAV = [
  { id: "general", label: "General", icon: "sliders" },
  { id: "tools", label: "Tools", icon: "wrench" },
  { id: "mcp", label: "MCP servers", icon: "plug" },
  { id: "skills", label: "Skills", icon: "book" },
  { id: "prompt", label: "System prompt", icon: "fileText" },
  { id: "shortcuts", label: "Shortcuts", icon: "keyboard" },
];

export function openSettings(app, tab = "general") {
  const nav = h("nav.set-nav");
  const pane = h("div.set-pane");
  const body = h("div.settings", nav, pane);
  const { close } = modal({ title: "Settings", body, wide: true });
  const show = (id) => {
    tab = id;
    nav.replaceChildren(...NAV.map((n) => h("button.set-nav-item", { class: n.id === id ? "active" : "", onclick: () => show(n.id) }, ico(n.icon, 15), h("span", { text: n.label }))));
    pane.replaceChildren();
    ({ general, tools, mcp, skills, prompt, shortcuts })[id](pane, app, close);
  };
  show(tab);
}

function row(label, desc, control) {
  return h("div.set-row", h("div", h("div.set-label", { text: label }), desc ? h("div.set-desc", { text: desc }) : null), control);
}

function seg(options, value, onChange) {
  const el = h("div.seg");
  const paint = (v) => el.replaceChildren(...options.map(([val, label]) => h("button", { class: val === v ? "active" : "", text: label, onclick: () => { paint(val); onChange(val); } })));
  paint(value);
  return el;
}

function toggle(value, onChange) {
  const el = h("button.switch", { class: value ? "on" : "", role: "switch", onclick: () => { value = !value; el.classList.toggle("on", value); onChange(value); } }, h("i"));
  return el;
}

function defaultModelPill(app) {
  const label = h("span", { text: app.defaultModel() });  // text, never HTML: ids are free-form
  const btn = h("button.model-pill.lg", {
    onclick: () => app.pickModel(btn, (id) => { prefs.set("defaultModel", id); label.textContent = id; }, app.defaultModel()),
  }, ico("cpu", 14), label);
  return btn;
}

function general(pane, app) {
  pane.append(
    h("h3", { text: "General" }),
    row("Theme", "Follow your system or pick one.", seg([["system", "System"], ["light", "Light"], ["dark", "Dark"]], prefs.get("theme", "system"), (v) => app.setTheme(v))),
    row("Chat width", "How much of the screen the conversation uses.", seg([["normal", "Normal"], ["wide", "Wide"], ["full", "Full"]], prefs.get("width", "wide"), (v) => app.setWidth(v))),
    row("Send message with", "The other combination inserts a newline.", seg([["enter", "Enter"], ["mod", `${modKey}+Enter`]], prefs.get("sendKey", "enter"), (v) => { prefs.set("sendKey", v); app.composer.paint(); })),
    row("Expand thinking", "Show model reasoning expanded while it streams.", toggle(prefs.get("expandThinking", false), (v) => prefs.set("expandThinking", v))),
    row("Desktop notifications", "Notify when a run finishes while this tab is in the background.", toggle(prefs.get("notify", false), async (v) => {
      if (v && "Notification" in window && Notification.permission !== "granted") {
        const p = await Notification.requestPermission();
        if (p !== "granted") { toast("Notifications were blocked by the browser", "warn"); return; }
      }
      prefs.set("notify", v);
    })),
    row("Default model", "Used for new sessions.", defaultModelPill(app)),
    h("div.set-foot", { text: `Data lives in ${app.config.home} — sessions are plain JSONL transcripts.` }),
  );
}

// ------------------------------------------------------------------ MCP

async function mcp(pane, app) {
  const list = h("div.srv-list", h("div.p-loading", { text: "Loading servers…" }));
  const formHost = h("div");
  pane.append(
    h("div.set-title-row", h("h3", { text: "MCP servers" }),
      h("div.row-gap", h("button.btn.btn-sm", { onclick: () => showImport() }, ico("code", 13), "Import JSON"),
        h("button.btn.btn-sm.btn-primary", { onclick: () => showForm() }, ico("plus", 13), "Add server"))),
    h("p.set-desc", { text: "Servers start once and are shared by all sessions. In Code Mode (recommended) their tools become Python functions — mcp.<name>.<tool>() — so the agent chains them in one script instead of filling the context with tool schemas." }),
    formHost, list);

  const refresh = async () => {
    try {
      const servers = await get("/api/mcp");
      list.replaceChildren(...(servers.length ? servers.map((s) => card(s)) : [h("div.set-empty", ico("plug", 22),
        h("p", { text: "No MCP servers configured." }),
        h("p.muted.small", { text: "Try the official GitHub, filesystem, Playwright or Postgres servers — or anything that speaks MCP over stdio or HTTP." }))]));
    } catch (err) { list.replaceChildren(h("div.p-note.err", { text: err.message })); }
  };

  const card = (s) => h("div.srv-card",
    h("div.srv-card-head",
      h("span.dot", { class: s.disabled ? "off" : s.error ? "err" : s.connected ? "ok" : "off" }),
      h("span.srv-name", { text: s.name }),
      h("span.badge", { class: s.mode === "code" ? "badge-accent" : "", text: s.mode === "code" ? "Code Mode" : "Direct" }),
      s.disabled ? h("span.badge", { text: "disabled" }) : null,
      h("span.ptab-fill"),
      h("button.switch", { class: s.disabled ? "" : "on", role: "switch", title: s.disabled ? "Enable" : "Disable", onclick: async () => {
        const config = { ...s.config };
        if (s.disabled) delete config.disabled; else config.disabled = true;
        await act(() => post("/api/mcp", { name: s.name, config }), s.disabled ? `${s.name} enabled` : `${s.name} disabled`);
      } }, h("i")),
      s.disabled ? null : h("button.icon-btn", { title: "Reconnect", html: icon("refresh", 14), onclick: async () => { await act(() => post(`/api/mcp/${s.name}/reconnect`), "Reconnected"); } }),
      h("button.icon-btn", { title: "Edit", html: icon("pencil", 14), onclick: () => showForm(s) }),
      h("button.icon-btn", { title: "Remove", html: icon("trash", 14), onclick: async () => {
        if (await confirmDialog({ title: `Remove ${s.name}?`, message: "The server is disconnected from all sessions and removed from config.json.", confirm: "Remove", danger: true })) {
          await act(() => del(`/api/mcp/${s.name}`), "Removed");
        }
      } })),
    h("div.srv-card-sub.mono", { text: s.config.url || [s.config.command, ...(s.config.args || [])].join(" ") }),
    s.error ? h("div.p-note.err", { text: s.error }) : null,
    s.tools.length ? h("div.srv-tools", s.tools.slice(0, 40).map((t) => h("code.cm-chip", { title: t.description, text: t.name })),
      s.tools.length > 40 ? h("span.muted.small", { text: `+${s.tools.length - 40} more` }) : null) : null);

  const act = async (fn, msg) => {
    try { await fn(); toast(msg); await refresh(); await app.reloadSession(); } catch (err) { toast(err.message, "error"); }
  };

  const showForm = (existing) => {
    const cfg = existing ? existing.config : {};
    const declared = String(cfg.transport || cfg.type || "").toLowerCase();
    let transport = !cfg.url ? "stdio" : declared === "sse" || /\/sse\/?$/.test(cfg.url) ? "sse" : "http";
    const name = h("input.input", { placeholder: "github", value: existing ? existing.name : "", disabled: !!existing || undefined });
    const command = h("input.input.mono", { placeholder: "npx", value: cfg.command || "" });
    const args = h("input.input.mono", { placeholder: "-y @modelcontextprotocol/server-github", value: (cfg.args || []).map(quote).join(" ") });
    const env = h("textarea.input.mono", { rows: 3, placeholder: "GITHUB_TOKEN=ghp_…" });
    env.value = Object.entries(cfg.env || {}).map(([k, v]) => `${k}=${v}`).join("\n");
    const cwd = h("input.input.mono", { placeholder: "(the session's workspace)", value: cfg.cwd || "" });
    const url = h("input.input.mono", { placeholder: "https://example.com/mcp", value: cfg.url || "" });
    const headers = h("textarea.input.mono", { rows: 2, placeholder: "Authorization: Bearer …" });
    headers.value = Object.entries(cfg.headers || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
    const timeout = h("input.input.mono", { type: "number", min: "0", step: "any", placeholder: "300", value: cfg.timeout ?? "" });
    let mode = cfg.mode || "code";
    let prefix = cfg.prefix !== false;
    let enabled = !cfg.disabled;
    const stdioFields = h("div.form-grid", field("Command", command), field("Arguments", args), field("Environment (KEY=value per line)", env), field("Working directory", cwd));
    const httpFields = h("div.form-grid", field("URL", url), field("Headers (Name: value per line)", headers));
    const prefixRow = row("Prefix tool names", "Direct tools are named <server>__<tool> so they can't clash with other servers.", toggle(prefix, (v) => { prefix = v; }));
    const swap = () => { stdioFields.hidden = transport !== "stdio"; httpFields.hidden = transport === "stdio"; prefixRow.hidden = mode !== "direct"; };
    const form = h("div.srv-form",
      h("div.form-grid.two", field("Name", name),
        field("Transport", seg([["stdio", "Local command (stdio)"], ["http", "Remote (HTTP)"], ["sse", "Remote (SSE)"]], transport, (v) => { transport = v; swap(); }))),
      stdioFields, httpFields,
      field("Exposure", seg([["code", "Code Mode — Python functions (recommended)"], ["direct", "Direct — model tools"]], mode, (v) => { mode = v; swap(); })),
      prefixRow,
      h("div.form-grid.two", field("Timeout per call (seconds, 0 = none)", timeout),
        row("Enabled", "A disabled server stays in config.json but isn't started.", toggle(enabled, (v) => { enabled = v; }))),
      h("div.row-gap.end",
        h("button.btn", { text: "Cancel", onclick: () => formHost.replaceChildren() }),
        h("button.btn.btn-primary", { text: existing ? "Save & reconnect" : "Add & connect", onclick: async (e) => {
          const n = (existing ? existing.name : name.value).trim();
          // Start from the stored config so keys the form doesn't show survive an edit.
          const config = { ...cfg };
          for (const k of ["command", "args", "env", "cwd", "url", "headers", "transport", "type", "mode", "prefix", "timeout", "disabled"]) delete config[k];
          config.mode = mode;
          if (transport === "stdio") {
            config.command = command.value.trim();
            config.args = splitArgs(args.value);
            const envObj = parsePairs(env.value, "=");
            if (Object.keys(envObj).length) config.env = envObj;
            if (cwd.value.trim()) config.cwd = cwd.value.trim();
          } else {
            config.url = url.value.trim();
            if (transport === "sse") config.transport = "sse";
            else if (/\/sse\/?$/.test(config.url)) config.transport = "http";  // don't let the URL imply SSE
            const hdr = parsePairs(headers.value, ":");
            if (Object.keys(hdr).length) config.headers = hdr;
          }
          if (mode === "direct" && !prefix) config.prefix = false;
          if (timeout.value.trim() !== "") {
            const t = Number(timeout.value);
            if (!Number.isFinite(t) || t < 0) { toast("Timeout must be a number of seconds ≥ 0", "error"); return; }
            config.timeout = t;
          }
          if (!enabled) config.disabled = true;
          e.target.disabled = true;
          e.target.textContent = enabled ? "Connecting…" : "Saving…";
          try {
            const res = await post("/api/mcp", { name: n, config });
            toast(!enabled ? `${n} saved (disabled)` : res.error ? `Saved, but connection failed: ${res.error}` : `${n} connected · ${res.tools.length} tools`, res.error && enabled ? "warn" : "info", 5000);
            formHost.replaceChildren();
            await refresh();
            await app.reloadSession();
          } catch (err) { toast(err.message, "error"); e.target.disabled = false; e.target.textContent = "Retry"; }
        } })));
    swap();
    formHost.replaceChildren(form);
    (existing ? command : name).focus();
  };

  const showImport = () => {
    const ta = h("textarea.input.mono", { rows: 10, placeholder: '{\n  "mcpServers": {\n    "github": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"] }\n  }\n}' });
    formHost.replaceChildren(h("div.srv-form",
      h("p.set-desc", { text: "Paste a Claude Desktop / Cursor style config. Each server is added in Code Mode unless it sets \"mode\"." }),
      ta,
      h("div.row-gap.end", h("button.btn", { text: "Cancel", onclick: () => formHost.replaceChildren() }),
        h("button.btn.btn-primary", { text: "Import", onclick: async () => {
          let data;
          try { data = JSON.parse(ta.value); } catch (err) { toast(`Invalid JSON: ${err.message}`, "error"); return; }
          const servers = data.mcpServers || data.servers || data;
          let ok = 0;
          for (const [n, c] of Object.entries(servers)) {
            try { await post("/api/mcp", { name: n, config: { mode: "code", ...c } }); ok++; } catch (err) { toast(`${n}: ${err.message}`, "error"); }
          }
          toast(`Imported ${ok} server${ok === 1 ? "" : "s"}`);
          formHost.replaceChildren();
          await refresh();
          await app.reloadSession();
        } }))));
    ta.focus();
  };

  refresh();
}

function field(label, control) { return h("label.field", h("span", { text: label }), control); }
function quote(a) { return /\s/.test(a) ? JSON.stringify(a) : a; }
function splitArgs(s) {
  const out = [];
  const re = /"((?:[^"\\]|\\.)*)"|'([^']*)'|(\S+)/g;
  let m;
  while ((m = re.exec(s))) out.push(m[1] !== undefined ? m[1].replace(/\\(.)/g, "$1") : m[2] !== undefined ? m[2] : m[3]);
  return out;
}
function parsePairs(text, sep) {
  const out = {};
  for (const line of text.split("\n")) {
    const i = line.indexOf(sep);
    if (i > 0) out[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  }
  return out;
}

// ------------------------------------------------------------------ skills / shortcuts

// ------------------------------------------------------------------ tools

async function tools(pane, app) {
  pane.append(h("h3", { text: "Tools" }), h("p.set-desc", { text: "The agent has exactly four built-in tools. They are served by ToolLoom's own workspace MCP server and called over the MCP protocol (in-memory transport) — there are no native tools. Everything else is MCP too." }));
  const host = h("div", h("div.p-loading", { text: "Asking the MCP server for its tools…" }));
  pane.append(host);
  try {
    const t = await get("/api/tools");
    const builtin = h("div.set-block",
      h("div.set-title-row", h("h4", { text: "Built-in · workspace server" }),
        h("span.row-gap", h("span.badge", { text: t.builtin.transport }), h("span.badge", { text: "direct" }))),
      h("div.tool-cards", t.builtin.tools.map((tool) => toolCard(tool))));
    const helpers = h("div.set-block", h("h4", { text: "Inside the python tool" }),
      h("p.set-desc", { text: "Instead of a shell tool and a pile of single-purpose tools, the python kernel ships these helpers:" }),
      h("div.tool-list", [
        ["sh(cmd)", "Run a shell command; prints output, returns .code / .out"],
        ["bg(cmd, name)", "Start a long-running process (dev server, watcher); .tail(), .wait_for(), .stop()"],
        ["jobs()", "List background processes"],
        ["mcp.<server>.<tool>(...)", "Code Mode: call any external MCP tool as a Python function"],
        ["save_skill(name, description, instructions, files)", "Create a reusable skill for future sessions"],
        ["import <module>", "Helpers saved in .toolloom/tools/ or ~/.toolloom/tools/"],
      ].map(([n, d]) => h("div.tl-item", h("code", { text: n }), h("span", { text: d })))));
    const ext = h("div.set-block", h("div.set-title-row", h("h4", { text: "External MCP servers" }),
      h("button.btn.btn-sm.btn-xs", { onclick: () => app.openSettings("mcp") }, ico("plug", 12), "Manage")),
      t.servers.length ? h("div.tool-list", t.servers.map((srv) => h("div.tl-item",
        h("code", { text: `${srv.name} · ${srv.mode === "code" ? "Code Mode" : "direct"} · ${srv.tools.length} tools` }),
        h("span", { text: srv.error || srv.tools.map((x) => x.name).join(", ") }))))
        : h("p.set-desc", { text: "None yet." }));
    host.replaceChildren(builtin, helpers, ext);
  } catch (err) { host.replaceChildren(h("div.p-note.err", { text: err.message })); }
}

function toolCard(tool) {
  const props = (tool.schema && tool.schema.properties) || {};
  const req = new Set((tool.schema && tool.schema.required) || []);
  const det = h("details.tcard");
  det.append(h("summary", h("code.tcard-name", { text: tool.name }),
    h("span.tcard-sig", { text: "(" + Object.keys(props).map((k) => req.has(k) ? k : `${k}?`).join(", ") + ")" }),
    h("span.ptab-fill"), h("span.tcard-chev", { html: icon("chevronRight", 13) })),
    h("div.tcard-body", h("pre.tcard-desc", { text: tool.description }),
      h("div.tool-list", Object.entries(props).map(([k, v]) => h("div.tl-item",
        h("code", { text: `${k}: ${v.type || "any"}${req.has(k) ? "" : ` = ${JSON.stringify(v.default)}`}` }),
        v.description ? h("span", { text: v.description }) : null)))));
  return det;
}

// ------------------------------------------------------------------ skills

async function skills(pane, app) {
  const sid = app.session?.id;
  const list = h("div.srv-list", h("div.p-loading", { text: "Loading skills…" }));
  const formHost = h("div");
  let scope = "global";
  let info = { global_dir: "~/.toolloom/skills", project_dir: ".toolloom/skills" };
  pane.append(
    h("div.set-title-row", h("h3", { text: "Skills" }),
      h("div.row-gap",
        h("button.btn.btn-sm", { onclick: () => showInstall() }, ico("download", 13), "Install"),
        h("button.btn.btn-sm.btn-primary", { onclick: () => showCreate() }, ico("plus", 13), "New skill"))),
    h("p.set-desc", { text: "Skills are folders with a SKILL.md (instructions) plus optional scripts. No toggles: every skill found is listed in the agent's prompt; the agent reads SKILL.md when a task matches and runs the scripts with python. The agent can also create skills itself with save_skill()." }),
    formHost, list);

  const scopeSeg = () => seg([["global", "Global — all projects"], ...(sid ? [["project", "This project"]] : [])], scope, (v) => { scope = v; });

  const refresh = async () => {
    try {
      info = await get(`/api/skills${sid ? "?" + q({ session: sid }) : ""}`);
      const label = { project: "project", "project-claude": "project · .claude", global: "global", claude: "~/.claude" };
      list.replaceChildren(...(info.skills.length ? info.skills.map((sk) => h("div.srv-card", { class: sk.shadowed ? "shadowed" : "" },
        h("div.srv-card-head", ico("book", 15),
          h("span.srv-name", { text: sk.name }),
          h("span.badge", { class: sk.scope.startsWith("project") ? "badge-accent" : "", text: label[sk.scope] || sk.scope }),
          sk.shadowed ? h("span.badge", { text: "overridden", title: "A skill with the same name has higher priority" }) : null,
          h("span.ptab-fill"),
          h("button.icon-btn", { title: "View / edit SKILL.md", html: icon("pencil", 14), onclick: () => showEdit(sk) }),
          h("button.icon-btn", { title: "Delete", html: icon("trash", 14), onclick: async () => {
            if (!(await confirmDialog({ title: `Delete skill ${sk.name}?`, message: `This removes the folder ${sk.dir}.`, confirm: "Delete", danger: true }))) return;
            try { await del(`/api/skills?${q({ path: sk.path, ...(sid ? { session: sid } : {}) })}`); toast("Skill deleted"); refresh(); app.reloadSession(); }
            catch (err) { toast(err.message, "error"); }
          } })),
        h("div.set-desc", { text: sk.description || "(no description)" }),
        sk.files.length ? h("div.srv-tools", sk.files.slice(0, 12).map((f) => h("code.cm-chip", { text: f })),
          sk.files.length > 12 ? h("span.muted.small", { text: `+${sk.files.length - 12}` }) : null) : null))
        : [h("div.set-empty", ico("book", 22), h("p", { text: "No skills yet." }),
          h("p.muted.small", { text: `Create one, install a .zip / SKILL.md / GitHub URL, or ask the agent to save one. Global skills live in ${info.global_dir}.` }))]));
    } catch (err) { list.replaceChildren(h("div.p-note.err", { text: err.message })); }
  };

  const done = async (msg) => { toast(msg); formHost.replaceChildren(); await refresh(); await app.reloadSession(); };

  const showCreate = () => {
    const name = h("input.input.mono", { placeholder: "release-notes" });
    const desc = h("input.input", { placeholder: "Draft release notes from git history. Use when asked for a changelog." });
    const body = h("textarea.input.mono", { rows: 10, placeholder: "# Release notes\n\n1. Run sh('git log --oneline <last-tag>..HEAD')\n2. Group commits by type…" });
    name.addEventListener("input", () => { name.value = name.value.toLowerCase().replace(/[^a-z0-9-]/g, "-"); });
    formHost.replaceChildren(h("div.srv-form",
      h("div.form-grid.two", field("Name", name), field("Install to", scopeSeg())),
      field("Description — tells the agent when to use it", desc),
      field("Instructions (SKILL.md body, Markdown)", body),
      h("div.row-gap.end", h("button.btn", { text: "Cancel", onclick: () => formHost.replaceChildren() }),
        h("button.btn.btn-primary", { text: "Create skill", onclick: async () => {
          try {
            await post("/api/skills", { name: name.value.trim(), description: desc.value, instructions: body.value, scope, session: sid });
            await done(`Skill ${name.value} created`);
          } catch (err) { toast(err.message, "error"); }
        } }))));
    name.focus();
  };

  const showInstall = () => {
    const url = h("input.input.mono", { placeholder: "https://github.com/anthropics/skills/tree/main/skills/pdf" });
    const fileInput = h("input", { type: "file", accept: ".zip,.md", hidden: true });
    const overwrite = h("input", { type: "checkbox" });
    const pick = h("button.dropzone", { onclick: () => fileInput.click() }, ico("download", 18), h("span", { text: "Choose a .zip or SKILL.md" }), h("span.muted.small", { text: "zip may contain one or many skill folders" }));
    const install = async (payload, btn) => {
      btn.disabled = true;
      const old = btn.textContent;
      btn.textContent = "Installing…";
      try {
        const r = await post("/api/skills/install", { ...payload, scope, session: sid, overwrite: overwrite.checked });
        await done(`Installed: ${r.installed.join(", ")}`);
      } catch (err) { toast(err.message, "error"); btn.disabled = false; btn.textContent = old; }
    };
    fileInput.onchange = async () => {
      const f = fileInput.files[0];
      if (f) await install({ filename: f.name, data: await fileToBase64(f) }, pick);
    };
    const urlBtn = h("button.btn.btn-primary", { text: "Install from URL", onclick: (e) => url.value.trim() && install({ url: url.value.trim() }, e.target) });
    formHost.replaceChildren(h("div.srv-form",
      field("Install to", scopeSeg()),
      h("div.install-grid", pick, h("div.install-url", field("Git repository or .zip URL", url), urlBtn)),
      fileInput,
      h("label.check", overwrite, h("span", { text: "Overwrite skills that already exist" })),
      h("div.row-gap.end", h("button.btn", { text: "Close", onclick: () => formHost.replaceChildren() }))));
  };

  const showEdit = async (sk) => {
    let data;
    try { data = await get(`/api/skills/file?${q({ path: sk.path, ...(sid ? { session: sid } : {}) })}`); }
    catch (err) { toast(err.message, "error"); return; }
    const ta = h("textarea.input.mono.editor", { rows: 18 });
    ta.value = data.content;
    const preview = h("div.md.small.skill-preview");
    let mode = "edit";
    const body = h("div", ta);
    formHost.replaceChildren(h("div.srv-form",
      h("div.set-title-row", h("h4", { text: `${sk.name} · SKILL.md` }),
        seg([["edit", "Edit"], ["preview", "Preview"]], mode, (v) => {
          mode = v;
          if (v === "preview") { renderMarkdown(preview, ta.value.replace(/^---[\s\S]*?---\s*/, "")); body.replaceChildren(preview); }
          else body.replaceChildren(ta);
        })),
      h("div.set-desc.mono", { text: sk.dir }),
      body,
      h("div.row-gap.end", h("button.btn", { text: "Cancel", onclick: () => formHost.replaceChildren() }),
        h("button.btn.btn-primary", { text: "Save", onclick: async () => {
          try { await post("/api/skills/file", { path: sk.path, content: ta.value, session: sid }); await done("Skill saved"); }
          catch (err) { toast(err.message, "error"); }
        } }))));
    ta.focus();
  };

  refresh();
}

// ------------------------------------------------------------------ system prompt

async function prompt(pane, app) {
  const sid = app.session?.id;
  pane.append(h("h3", { text: "System prompt" }));
  const host = h("div", h("div.p-loading", { text: "Loading…" }));
  pane.append(host);
  let data;
  try { data = await get(`/api/prompt${sid ? "?" + q({ session: sid }) : ""}`); }
  catch (err) { host.replaceChildren(h("div.p-note.err", { text: err.message })); return; }
  let tab = "base";
  const tabs = h("div");
  const body = h("div.prompt-body");

  // A failed save must say so (and keep the text), not fail silently.
  const save = (fn, msg) => async () => {
    try { await fn(); } catch (err) { return toast(err.message, "error"); }
    toast(msg);
    reload().catch((err) => toast(err.message, "error"));
  };
  const editor = (value, rows = 16) => { const ta = h("textarea.input.mono.editor", { rows }); ta.value = value; return ta; };

  const views = {
    base: () => {
      const ta = editor(data.base, 18);
      return [h("p.set-desc", { text: "The core instructions every session starts with. Tool guidance, Code Mode APIs, skills, toolbox and AGENTS.md files are appended automatically after it." }),
        ta,
        h("div.row-gap.end",
          h("span.muted.small.grow", { text: data.custom ? `Custom · saved in ${data.file}` : "Using the built-in default" }),
          h("button.btn", { text: "Reset to default", onclick: save(() => post("/api/prompt", { base: "" }), "Reset to default") }),
          h("button.btn.btn-primary", { text: "Save", onclick: save(() => post("/api/prompt", { base: ta.value }), "System prompt saved — applies from the next message") }))];
    },
    global: () => {
      const ta = editor(data.global_instructions, 14);
      return [h("p.set-desc", { text: `Personal instructions for every project (${data.global_file}). Your preferences, conventions, tools you like.` }),
        ta,
        h("div.row-gap.end", h("button.btn.btn-primary", { text: "Save", onclick: save(() => post("/api/prompt/instructions", { scope: "global", content: ta.value }), "Saved") }))];
    },
    project: () => {
      if (!sid) return [h("p.set-desc", { text: "Open a session to edit that project's AGENTS.md." })];
      const ta = editor(data.project_instructions, 14);
      return [h("p.set-desc", { text: `Project instructions, read from ${data.project_file}. Also picked up from CLAUDE.md. Commit it so the whole team shares it.` }),
        ta,
        h("div.row-gap.end", h("button.btn.btn-primary", { text: "Save", onclick: save(() => post("/api/prompt/instructions", { scope: "project", session: sid, content: ta.value }), "Saved") }))];
    },
    preview: () => {
      if (!data.preview) return [h("p.set-desc", { text: "Open a session to preview its full assembled prompt." })];
      return [h("p.set-desc", { text: `The exact system prompt the model receives in this session (~${Math.round(data.preview.length / 4).toLocaleString()} tokens).` }),
        h("div.row-gap.end", h("button.btn.btn-sm", { onclick: () => navigator.clipboard.writeText(data.preview).then(() => toast("Copied")) }, ico("copy", 13), "Copy")),
        h("pre.prompt-preview", { text: data.preview })];
    },
  };
  const paint = () => {
    tabs.replaceChildren(seg([["base", "Base prompt"], ["global", "Global AGENTS.md"], ["project", "Project AGENTS.md"], ["preview", "Full preview"]], tab, (v) => { tab = v; body.replaceChildren(...views[v]()); }));
    body.replaceChildren(...views[tab]());
  };
  const reload = async () => { data = await get(`/api/prompt${sid ? "?" + q({ session: sid }) : ""}`); paint(); };
  host.replaceChildren(tabs, body);
  paint();
}

function shortcuts(pane) {
  const k = (keys) => h("span.keys", keys.split(" ").map((x) => h("kbd", { text: x })));
  const rows = [
    ["Command palette", `${modKey} K`], ["New session", `${modKey} Shift O`], ["Toggle sidebar", `${modKey} B`],
    ["Toggle inspector", `${modKey} J`], ["Focus composer", "/"], ["Stop the agent", "Esc"],
    ["Edit last message", "↑"], ["Mention a file", "@"], ["Slash commands", "/"], ["Newline", "Shift Enter"],
  ];
  pane.append(h("h3", { text: "Keyboard shortcuts" }), h("div.kbd-table", rows.map(([l, keys]) => h("div.kbd-row", h("span", { text: l }), k(keys)))));
}
