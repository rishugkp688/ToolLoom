// Right-hand inspector: Changes · Files · Context · Tools.
import { h, ico, $, fmtTokens, basename, dirname, langOf, copyText, prefs, toast } from "./util.js";
import { icon } from "./icons.js";
import { get, post, q } from "./api.js";
import { lineDiff, diffStats, diffView, parseUnified, foldContext, codeView } from "./diff.js";
import { renderMarkdown } from "./markdown.js";

const TABS = [
  { id: "changes", label: "Changes", icon: "diff" },
  { id: "files", label: "Files", icon: "folder" },
  { id: "context", label: "Context", icon: "layers" },
  { id: "tools", label: "Tools", icon: "plug" },
];

const BUILTIN_TOOLS = [
  ["read", "Read files and list directories, with line numbers."],
  ["write", "Create or overwrite a file."],
  ["edit", "Exact string replacement inside a file."],
  ["python", "Persistent Python kernel: your shell (sh()), tool factory and Code Mode runtime."],
];

export class Panel {
  constructor(app) {
    this.app = app;
    this.tab = prefs.get("panelTab", "changes");
    this.changesMode = "session";
    this.filesOpen = new Set([""]);
    this.preview = null;
    this.tabsEl = $("#panel-tabs");
    this.bodyEl = $("#panel-body");
    this.renderTabs();
  }

  get session() { return this.app.session; }

  renderTabs() {
    this.tabsEl.replaceChildren(
      ...TABS.map((t) => h("button.ptab", { class: t.id === this.tab ? "active" : "", onclick: () => this.show(t.id) },
        ico(t.icon, 14), h("span", { text: t.label }),
        t.id === "changes" && this.changeCount ? h("span.ptab-badge", { text: this.changeCount }) : null)),
      h("span.ptab-fill"),
      h("button.icon-btn", { title: "Close panel", html: icon("x", 15), onclick: () => this.app.togglePanel(false) }));
  }

  show(tab) {
    this.tab = tab;
    prefs.set("panelTab", tab);
    this.renderTabs();
    this.render();
  }

  render() {
    if (!this.app.panelOpen) return;
    const s = this.session;
    if (!s) {
      this.bodyEl.replaceChildren(h("div.p-empty", ico("sparkles", 22), h("p", { text: "Start a session to inspect its changes, files, context and tools." })));
      return;
    }
    const fn = { changes: () => this.renderChanges(), files: () => this.renderFiles(), context: () => this.renderContext(), tools: () => this.renderTools() }[this.tab];
    fn();
  }

  refreshSoon() {
    clearTimeout(this._t);
    this._t = setTimeout(() => { this.updateBadge(); if (this.app.panelOpen && this.tab !== "context") this.render(); }, 400);
  }

  // ------------------------------------------------------------ changes

  sessionEdits() {
    const files = new Map();
    const results = {};
    for (const m of this.session?.messages || []) if (m.role === "tool") results[m.tool_call_id] = m;
    for (const m of this.session?.messages || []) {
      if (m.role !== "assistant") continue;
      for (const c of m.tool_calls || []) {
        if (c.name !== "write" && c.name !== "edit") continue;
        const r = results[c.id];
        if (r && r.is_error) continue;
        const path = c.arguments.path;
        if (!path) continue;
        const rows = c.name === "write" ? lineDiff("", c.arguments.content || "") : lineDiff(c.arguments.old_string || "", c.arguments.new_string || "");
        const entry = files.get(path) || { path, edits: [], add: 0, del: 0, created: false };
        const st = diffStats(rows);
        entry.add += st.add; entry.del += st.del;
        if (c.name === "write" && !entry.edits.length) entry.created = (r?.content || "").startsWith("Created");
        entry.edits.push({ kind: c.name, rows, args: c.arguments });
        files.set(path, entry);
      }
    }
    return [...files.values()];
  }

  updateBadge() {
    const n = this.sessionEdits().length;
    if (n !== this.changeCount) { this.changeCount = n; this.renderTabs(); }
  }

  async renderChanges() {
    const seg = h("div.seg",
      h("button", { class: this.changesMode === "session" ? "active" : "", text: "This session", onclick: () => { this.changesMode = "session"; this.render(); } }),
      h("button", { class: this.changesMode === "git" ? "active" : "", text: "Git working tree", onclick: () => { this.changesMode = "git"; this.render(); } }));
    const list = h("div.p-list");
    this.bodyEl.replaceChildren(h("div.p-toolbar", seg, h("button.icon-btn", { title: "Refresh", html: icon("refresh", 14), onclick: () => this.render() })), list);
    if (this.changesMode === "session") {
      const edits = this.sessionEdits();
      if (!edits.length) {
        list.append(h("div.p-empty", ico("diff", 22), h("p", { text: "No files changed in this session yet." })));
        return;
      }
      list.append(h("div.p-summary", { text: `${edits.length} file${edits.length > 1 ? "s" : ""} · ` },
        h("span.add", { text: `+${edits.reduce((a, e) => a + e.add, 0)}` }), " ",
        h("span.del", { text: `−${edits.reduce((a, e) => a + e.del, 0)}` })));
      for (const f of edits) {
        list.append(this.fileRow(f.path, f.created ? "A" : "M", f.add, f.del, () => h("div.p-diffs",
          f.edits.map((e) => h("div.p-diff",
            h("div.p-diff-head", { text: e.kind === "write" ? "Wrote file" : "Edit" }),
            diffView(e.kind === "write" ? e.rows.map((r, i) => ({ ...r, b: i + 1 })) : foldContext(e.rows.map((r) => r)), langOf(f.path)))))));
      }
    } else {
      list.append(h("div.p-loading", { text: "Reading git status…" }));
      try {
        const res = await get(`/api/sessions/${this.session.id}/changes`);
        list.innerHTML = "";
        if (!res.git) { list.append(h("div.p-empty", ico("gitBranch", 22), h("p", { text: "This workspace is not a git repository." }))); return; }
        if (!res.files.length) { list.append(h("div.p-empty", ico("check", 22), h("p", { text: `Working tree clean on ${res.branch || "HEAD"}.` }))); return; }
        list.append(h("div.p-summary", { text: `${res.files.length} changed on ${res.branch || "HEAD"}` }));
        for (const f of res.files) {
          const rows = parseUnified(f.diff);
          const st = diffStats(rows);
          const code = { added: "A", deleted: "D", renamed: "R" }[f.status] || "M";
          list.append(this.fileRow(f.path, code, st.add, st.del, () => rows.length ? diffView(rows, langOf(f.path)) : h("div.p-note", { text: "No textual diff (binary or empty)." })));
        }
      } catch (err) { list.replaceChildren(h("div.p-empty", h("p", { text: err.message }))); }
    }
  }

  fileRow(path, status, add, del, renderBody) {
    let body = null;
    const row = h("div.p-file");
    const head = h("button.p-file-head", {
      onclick: () => {
        row.classList.toggle("open");
        if (row.classList.contains("open")) { body = renderBody(); row.append(body); } else if (body) { body.remove(); body = null; }
      },
    }, h("span.p-chev", { html: icon("chevronRight", 13) }),
      h("span.p-status", { class: `st-${status}`, text: status }),
      h("span.p-path", h("span.p-name", { text: basename(path) }), h("span.p-dir", { text: dirname(path) })),
      h("span.tool-stats", add ? h("span.add", { text: `+${add}` }) : null, del ? h("span.del", { text: `−${del}` }) : null),
      h("span.p-file-act", { title: "Open file", html: icon("eye", 14), onclick: (e) => { e.stopPropagation(); this.openFile(path); } }));
    row.append(head);
    return row;
  }

  // ------------------------------------------------------------ files

  openFile(path) {
    this.preview = path;
    this.show("files");
  }

  async renderFiles() {
    const s = this.session;
    if (this.preview) return this.renderPreview(this.preview);
    const tree = h("div.tree");
    this.bodyEl.replaceChildren(
      h("div.p-toolbar", h("span.p-root", ico("folderOpen", 14), h("span", { text: basename(s.workspace), title: s.workspace })),
        h("span.ptab-fill"),
        h("button.icon-btn", { title: "Copy path", html: icon("copy", 14), onclick: () => copyText(s.workspace) }),
        h("button.icon-btn", { title: "Refresh", html: icon("refresh", 14), onclick: () => this.render() })),
      tree);
    await this.renderDir(tree, "", 0);
  }

  async renderDir(container, path, depth) {
    let entries;
    try { entries = await get(`/api/sessions/${this.session.id}/files?${q({ path })}`); }
    catch (err) { container.append(h("div.p-note", { text: err.message })); return; }
    if (!entries.length && depth === 0) container.append(h("div.p-empty", h("p", { text: "Empty workspace" })));
    for (const e of entries) {
      const row = h("button.tree-row", { style: { paddingLeft: `${10 + depth * 14}px` } },
        e.dir ? h("span.tree-chev", { html: icon("chevronRight", 12) }) : h("span.tree-chev"),
        ico(e.dir ? "folder" : "file", 14, e.dir ? "dir-ico" : ""),
        h("span.tree-name", { text: e.name }));
      container.append(row);
      if (e.dir) {
        const kids = h("div.tree-kids");
        container.append(kids);
        const open = async () => {
          row.classList.add("open");
          this.filesOpen.add(e.path);
          kids.innerHTML = "";
          await this.renderDir(kids, e.path, depth + 1);
        };
        row.onclick = async () => {
          if (row.classList.contains("open")) { row.classList.remove("open"); this.filesOpen.delete(e.path); kids.innerHTML = ""; }
          else await open();
        };
        if (this.filesOpen.has(e.path)) open();
      } else {
        row.onclick = () => { this.preview = e.path; this.render(); };
      }
    }
  }

  async renderPreview(path) {
    const s = this.session;
    const content = h("div.preview-body", h("div.p-loading", { text: "Loading…" }));
    this.bodyEl.replaceChildren(
      h("div.p-toolbar",
        h("button.icon-btn", { title: "Back", html: icon("arrowLeft", 15), onclick: () => { this.preview = null; this.render(); } }),
        h("span.p-root.mono", { text: path, title: path }),
        h("span.ptab-fill"),
        h("button.icon-btn", { title: "Mention in message", html: icon("at", 15), onclick: () => this.app.composer.insertMention(path) }),
        h("button.icon-btn", { title: "Copy path", html: icon("copy", 14), onclick: () => copyText(path) })),
      content);
    try {
      const f = await get(`/api/sessions/${s.id}/file?${q({ path })}`);
      content.innerHTML = "";
      if (f.image) content.append(h("div.preview-img", h("img", { src: `/api/sessions/${s.id}/raw?${q({ path })}`, alt: path })));
      else if (f.binary) content.append(h("div.p-empty", h("p", { text: `Binary file · ${fmtTokens(f.size)} bytes` })));
      else if (langOf(path) === "markdown") {
        const md = h("div.md.preview-md");
        renderMarkdown(md, f.content);
        content.append(md);
      } else {
        content.append(codeView(f.content, langOf(path), { max: 3000 }));
        if (f.truncated) content.append(h("div.p-note", { text: "Preview truncated." }));
      }
    } catch (err) { content.replaceChildren(h("div.p-empty", h("p", { text: err.message }))); }
  }

  // ------------------------------------------------------------ context

  renderContext() {
    const s = this.session;
    const used = this.app.ctxUsed || 0, win = s.context_window || 0;
    const pct = win ? Math.min(100, Math.round((100 * used) / win)) : 0;
    const msgs = s.messages || [];
    const toolCalls = msgs.filter((m) => m.role === "tool").length;
    const userMsgs = msgs.filter((m) => m.role === "user").length;
    const focus = h("input.input", { placeholder: "Optional: what should the summary focus on?" });
    const usage = s.usage || {};
    const summary = h("div");
    if (s.summary) {
      const det = h("details.ctx-summary", h("summary", ico("layers", 14), h("span", { text: "Compacted history summary" })));
      const body = h("div.md.small");
      renderMarkdown(body, s.summary);
      det.append(body);
      summary.append(det);
    }
    this.bodyEl.replaceChildren(h("div.p-pad",
      h("div.ctx-hero", ring(pct, 76, 7),
        h("div", h("div.ctx-big", { text: `${fmtTokens(used)} / ${fmtTokens(win)}` }),
          h("div.muted", { text: `${pct}% of the context window in use` }),
          h("div.muted.small", { text: s.model }))),
      h("div.ctx-bar", h("div", { style: { width: `${pct}%` }, class: pct > 80 ? "hot" : pct > 55 ? "warm" : "" }),
        h("i", { style: { left: "55%" }, title: "Old tool outputs get pruned here" }),
        h("i", { style: { left: "80%" }, title: "Auto-compaction triggers here" })),
      h("div.ctx-legend", h("span", { text: "Prune at 55%" }), h("span", { text: "Compact at 80%" })),
      h("div.stat-grid",
        stat("Messages", userMsgs), stat("Tool calls", toolCalls),
        stat("Input tokens", fmtTokens(usage.input_tokens)), stat("Output tokens", fmtTokens(usage.output_tokens)),
        stat("Cache hits", fmtTokens(usage.cache_read_tokens)), stat("Compacted", s.summary ? "Yes" : "No")),
      summary,
      h("div.p-section", h("h4", { text: "Compact now" }),
        h("p.muted.small", { text: "Summarises older turns into a structured hand-off note and keeps recent turns verbatim." }),
        focus,
        h("button.btn.btn-block", { text: "Compact conversation", onclick: (e) => this.app.compact(focus.value.trim(), e.target) })),
      h("div.p-section", h("h4", { text: "Python kernel" }),
        h("p.muted.small", { text: "Variables, imports and helpers persist between python calls in this session." }),
        h("button.btn.btn-block", { text: "Restart kernel", onclick: () => this.app.restartKernel() }))));
  }

  // ------------------------------------------------------------ tools

  renderTools() {
    const s = this.session;
    const ext = (s.servers || []).filter((x) => !x.builtin);
    const section = (title, action, ...kids) => h("div.p-section", h("div.p-sec-head", h("h4", { text: title }), action || null), ...kids);
    this.bodyEl.replaceChildren(h("div.p-pad",
      h("div.cm-explainer", ico("zap", 16),
        h("div", h("b", { text: "Code Mode" }), h("p", { text: "External MCP servers aren't dumped into the model's tool list. They become Python functions — mcp.server.tool() — inside the kernel, so the agent chains calls in one script and only the printed result enters context." }))),
      section("Built-in · workspace MCP server", h("span.badge", { text: "via MCP" }),
        h("div.tool-list", BUILTIN_TOOLS.map(([n, d]) => h("div.tl-item", h("code", { text: n }), h("span", { text: d }))))),
      section("MCP servers", h("button.btn.btn-sm", { onclick: () => this.app.openSettings("mcp") }, ico("plus", 13), "Add"),
        ext.length ? ext.map((srv) => serverCard(srv)) : h("div.p-note", { text: "No external servers yet. Add one (GitHub, Playwright, Postgres…) and it shows up here as mcp.<name>.<tool>()." })),
      section(`Skills (${(s.skills || []).length})`, h("button.btn.btn-sm", { onclick: () => this.app.openSettings("skills") }, ico("sliders", 13), "Manage"),
        (s.skills || []).length ? h("div.tool-list", s.skills.map((k) => h("div.tl-item", { title: k.path }, h("code", { text: k.name }), h("span", { text: k.description }))))
          : h("div.p-note", { text: "Drop skill folders (with SKILL.md) into .toolloom/skills/ or ~/.claude/skills/ — they're picked up automatically." })),
      section(`Toolbox (${(s.toolbox || []).length})`, null,
        (s.toolbox || []).length ? h("div.tool-list", s.toolbox.map((k) => h("div.tl-item", { title: k.path }, h("code", { text: `import ${k.name}` }), h("span", { text: k.doc }))))
          : h("div.p-note", { text: "Helpers the agent saves to .toolloom/tools/ become importable in every future session." }))));
  }
}

function serverCard(srv) {
  const det = h("details.srv");
  det.append(h("summary",
    h("span.dot", { class: srv.error ? "err" : srv.connected ? "ok" : "off" }),
    h("span.srv-name", { text: srv.name }),
    h("span.badge", { class: srv.mode === "code" ? "badge-accent" : "", text: srv.mode === "code" ? "Code Mode" : "direct" }),
    h("span.ptab-fill"),
    h("span.muted.small", { text: srv.error ? "error" : `${srv.tools.length} tools` })),
    srv.error ? h("div.p-note.err", { text: srv.error }) : null,
    h("div.tool-list", (srv.tool_details || srv.tools.map((t) => ({ name: t }))).map((t) =>
      h("div.tl-item", h("code", { text: srv.mode === "code" ? `mcp.${srv.name.replace(/\W/g, "_")}.${t.name.replace(/\W/g, "_")}()` : `${srv.name}__${t.name}` }),
        h("span", { text: (t.description || "").split("\n")[0] })))));
  return det;
}

function stat(label, value) {
  return h("div.stat", h("div.stat-v", { text: String(value ?? "—") }), h("div.stat-l", { text: label }));
}

export function ring(pct, size = 18, stroke = 2.5) {
  const r = (size - stroke) / 2, c = 2 * Math.PI * r;
  const cls = pct > 80 ? "hot" : pct > 55 ? "warm" : "";
  const svg = `<svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" class="ring ${cls}">
    <circle cx="${size / 2}" cy="${size / 2}" r="${r}" stroke-width="${stroke}" class="ring-bg" fill="none"/>
    <circle cx="${size / 2}" cy="${size / 2}" r="${r}" stroke-width="${stroke}" class="ring-fg" fill="none"
      stroke-dasharray="${c}" stroke-dashoffset="${c * (1 - pct / 100)}" transform="rotate(-90 ${size / 2} ${size / 2})" stroke-linecap="round"/></svg>`;
  return h("span.ring-wrap", { html: svg });
}

export { toast, post };
