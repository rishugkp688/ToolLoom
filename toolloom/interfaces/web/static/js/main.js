// ToolLoom web UI — application shell. All agent logic lives in the backend.
import { h, ico, $, prefs, toast, menu, copyText, download, confirmDialog, modal, relTime, basename, fmtTokens, modKey } from "./util.js";
import { icon } from "./icons.js";
import { get, post, del } from "./api.js";
import { TurnView, userBubble, renderHistory } from "./transcript.js";
import { Composer } from "./composer.js";
import { Panel } from "./panel.js";
import { openModelPicker, modelName, rememberModel, setBackends, backendOf, backendLabel, qualify, sameModel, migrateModelPrefs } from "./models.js";
import { openSettings } from "./settings.js";
import { openPalette } from "./palette.js";
import { pickFolder, rememberWorkspace } from "./folder.js";

const SUGGESTIONS = [
  { icon: "compass", title: "Explain this codebase", sub: "Architecture, entry points and how it fits together", text: "Give me a tour of this codebase: what it does, how it's structured, and the key entry points." },
  { icon: "bug", title: "Find and fix a bug", sub: "Run the tests, find failures, fix them", text: "Run the test suite, find what's failing and fix it. Verify the fix by running the tests again." },
  { icon: "flask", title: "Write tests", sub: "Cover the most important untested code", text: "Find the most important code that has no tests and write focused tests for it. Run them." },
  { icon: "wrench", title: "Build a tool", sub: "Write a reusable helper into the toolbox", text: "Write a reusable Python helper for this project and save it to .toolloom/tools/ so future sessions can import it." },
];

// A user bubble waiting for the running turn to take it, and back.
function markQueued(bubble) {
  bubble.classList.add("pending-steer", "queued");
  if (!bubble.querySelector(".queued-note")) {
    bubble.querySelector(".msg-user-inner")?.append(h("div.queued-note", ico("clock", 12), h("span", { text: "Queued — delivered at the next step" })));
  }
}
function unqueue(bubble) {
  bubble.classList.remove("pending-steer", "queued");
  bubble.querySelector(".queued-note")?.remove();
}

class App {
  constructor() {
    this.config = {};
    this.models = [];
    this.sessions = [];
    this.session = null;       // full info of the open session
    this.draft = null;         // {workspace, model, effort} when no session is open
    this.turn = null;          // live TurnView
    this.es = null;
    this.seq = 0;
    this.running = false;
    this.ctxUsed = 0;
    this.panelOpen = prefs.get("panel", false);
    this.thread = $("#thread");
    this.scroller = $("#scroller");
  }

  async init() {
    this.paintStatic();
    this.composer = new Composer({
      onSend: (t, images) => this.send(t, images),
      onStop: () => this.stop(),
      commands: () => this.slashCommands(),
      getSessionId: () => this.session?.id,
      ensureSession: () => this.ensureSession(),
    });
    this.panel = new Panel(this);
    this.applyPanel();
    this.bindKeys();
    this.bindScroll();
    matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => this.setTheme(prefs.get("theme", "system"), false));

    this.config = await get("/api/config");
    setBackends(this.config.backends);
    migrateModelPrefs();
    this.draft = { workspace: prefs.get("recentWorkspaces", [])[0] || this.config.workspace, model: this.defaultModel(), effort: this.config.effort ?? null };
    get("/api/models").then((m) => { this.models = m; this.paintTopbar(); }).catch(() => toast("Could not load the model list", "warn"));
    await this.loadSessions();
    const target = location.hash.slice(1) || prefs.get("lastSession");
    if (target && this.sessions.some((s) => s.id === target)) await this.openSession(target);
    else this.showDraft();
    setInterval(() => { if (!document.hidden) this.loadSessions(); }, 15000);
  }

  setWidth(mode) {
    prefs.set("width", mode);
    applyWidth(mode);
  }

  defaultModel() { return qualify(prefs.get("defaultModel", null) || this.config.model); }

  // ------------------------------------------------------------ static chrome

  paintStatic() {
    $("#sb-collapse").innerHTML = icon("panelLeft", 17);
    $("#sb-open").innerHTML = icon("panelLeft", 17);
    $("#new-session").innerHTML = icon("plus", 15) + `<span>New session</span><kbd>${modKey} ⇧ O</kbd>`;
    $("#open-palette").innerHTML = icon("search", 16);
    $(".logo").innerHTML = icon("logo", 20);
    $("#open-settings").innerHTML = icon("sliders", 16) + "<span>Settings</span>";
    $("#panel-toggle").innerHTML = icon("panelRight", 17);
    $("#tb-more").innerHTML = icon("more", 17);
    $("#jump").innerHTML = icon("arrowDown", 16);
    this.paintThemeBtn();

    $("#sb-collapse").onclick = () => this.toggleSidebar(false);
    $("#sb-open").onclick = () => this.toggleSidebar(true);
    $("#sb-scrim").onclick = () => this.toggleSidebar(false);
    $("#new-session").onclick = () => this.showDraft();
    $("#open-palette").onclick = () => openPalette(this);
    $("#open-settings").onclick = () => this.openSettings();
    $("#theme-toggle").onclick = () => this.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
    $("#panel-toggle").onclick = () => this.togglePanel();
    $("#tb-more").onclick = (e) => this.moreMenu(e.currentTarget);
    $("#ctx-btn").onclick = () => { this.togglePanel(true); this.panel.show("context"); };
    $("#tb-title").onclick = () => this.renameInline();
    $("#tb-workspace").onclick = () => this.session ? (this.togglePanel(true), this.panel.show("files")) : this.chooseWorkspace();
    $("#model-pill").onclick = (e) => this.pickModel(e.currentTarget, (id) => this.setModel(id), this.currentModel());
    $("#effort-pill").onclick = (e) => this.pickEffort(e.currentTarget);
    $("#session-filter").addEventListener("input", () => this.renderSessions());
    $("#jump").onclick = () => this.scrollBottom(true);
  }

  paintThemeBtn() {
    $("#theme-toggle").innerHTML = icon(document.documentElement.dataset.theme === "dark" ? "sun" : "moon", 16);
  }

  setTheme(choice, save = true) {
    if (save) prefs.set("theme", choice);
    const t = choice === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : choice;
    document.documentElement.dataset.theme = t;
    this.paintThemeBtn();
  }

  toggleSidebar(force) {
    const mobile = innerWidth < 760;
    if (mobile) {
      document.documentElement.classList.toggle("sb-mobile-open", force ?? !document.documentElement.classList.contains("sb-mobile-open"));
      return;
    }
    const show = force ?? document.documentElement.classList.contains("no-sidebar");
    document.documentElement.classList.toggle("no-sidebar", !show);
    prefs.set("sidebar", show);
  }

  togglePanel(force) {
    this.panelOpen = force ?? !this.panelOpen;
    prefs.set("panel", this.panelOpen);
    this.applyPanel();
  }

  applyPanel() {
    document.documentElement.classList.toggle("panel-open", this.panelOpen);
    $("#panel-toggle").classList.toggle("active", this.panelOpen);
    if (this.panelOpen) this.panel.render();
  }

  // ------------------------------------------------------------ sessions

  async loadSessions() {
    try { this.sessions = await get("/api/sessions"); } catch { return; }
    this.renderSessions();
  }

  renderSessions() {
    const nav = $("#sessions");
    const filter = $("#session-filter").value.trim().toLowerCase();
    const items = this.sessions.filter((s) => !filter || (s.title || "").toLowerCase().includes(filter) || s.workspace.toLowerCase().includes(filter));
    nav.replaceChildren();
    if (!items.length) {
      nav.append(h("div.sb-empty", { text: filter ? "No sessions match." : "No sessions yet." }));
      return;
    }
    // Group by project (workspace folder); projects ordered by their most recent session.
    const projects = new Map();
    for (const s of items) {
      if (!projects.has(s.workspace)) projects.set(s.workspace, []);
      projects.get(s.workspace).push(s);
    }
    const collapsed = new Set(prefs.get("collapsedProjects", []));
    for (const [ws, list] of projects) {
      const isOpen = !collapsed.has(ws) || list.some((s) => s.id === this.session?.id);
      const group = h("section.sb-project", { class: isOpen ? "open" : "" });
      const head = h("div.sb-project-head", { title: ws },
        h("button.sb-project-toggle", {
          onclick: () => {
            const set = new Set(prefs.get("collapsedProjects", []));
            if (set.has(ws)) set.delete(ws); else set.add(ws);
            prefs.set("collapsedProjects", [...set]);
            this.renderSessions();
          },
        }, h("span.sb-caret", { html: icon("chevronRight", 12) }), h("span.sb-project-name", { text: basename(ws) }),
          h("span.sb-count", { text: list.length })),
        h("button.sb-project-new", { title: `New session in ${basename(ws)}`, html: icon("plus", 14), onclick: () => { rememberWorkspace(ws); this.showDraft(ws); } }));
      group.append(head);
      if (isOpen) {
        for (const s of list) {
          const running = s.running || (this.running && this.session?.id === s.id);
          group.append(h("div.sb-item", { class: this.session?.id === s.id ? "active" : "", onclick: () => this.openSession(s.id) },
            running ? h("span.braille.sb-run") : null,
            h("span.sb-title", { text: s.title || "New session" }),
            h("span.sb-time", { text: relTime(s.updated) }),
            h("button.sb-more", { title: "Session options", html: icon("more", 14), onclick: (e) => { e.stopPropagation(); this.sessionMenu(e.currentTarget, s); } })));
        }
      }
      nav.append(group);
    }
  }

  sessionMenu(anchor, s) {
    menu(anchor, [
      { label: "Rename", icon: "pencil", run: () => this.rename(s) },
      { label: "Export as Markdown", icon: "download", run: () => this.exportSession(s.id) },
      { label: "Copy workspace path", icon: "copy", run: () => copyText(s.workspace) },
      "-",
      { label: "Delete", icon: "trash", danger: true, run: () => this.deleteSession(s) },
    ]);
  }

  async rename(s) {
    const title = prompt("Rename session", s.title || "");
    if (!title || !title.trim()) return;
    try { await post(`/api/sessions/${s.id}/title`, { title: title.trim() }); } catch (err) { return toast(err.message, "error"); }
    if (this.session?.id === s.id) { this.session.title = title.trim(); this.paintTopbar(); }
    this.loadSessions();
  }

  renameInline() {
    if (!this.session) return;
    const el = $("#tb-title");
    const input = h("input.tb-title-input", { value: this.session.title || "" });
    el.replaceWith(input);
    input.focus();
    input.select();
    const finish = async (save) => {
      input.replaceWith(el);
      const t = input.value.trim();
      if (save && t && t !== this.session.title) {
        try { await post(`/api/sessions/${this.session.id}/title`, { title: t }); } catch (err) { return toast(err.message, "error"); }
        this.session.title = t;
        this.paintTopbar();
        this.loadSessions();
      }
    };
    input.addEventListener("keydown", (e) => { if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); });
    input.addEventListener("blur", () => finish(true), { once: true });
  }

  async deleteSession(s) {
    const ok = await confirmDialog({ title: "Delete session?", message: `“${s.title || "Untitled"}” will be deleted. Files in ${s.workspace} are not touched.`, confirm: "Delete", danger: true });
    if (!ok) return;
    try { await del(`/api/sessions/${s.id}`); } catch (err) { return toast(err.message, "error"); }
    if (this.session?.id === s.id) this.showDraft();
    toast("Session deleted");
    this.loadSessions();
  }

  showDraft(workspace) {
    this.detach();
    this.session = null;
    this.turn = null;
    this.running = false;
    this.ctxUsed = 0;
    this.draft = {
      workspace: workspace || this.draft?.workspace || this.config.workspace,
      model: this.draft?.model || this.defaultModel(),
      effort: this.draft ? this.draft.effort : this.config.effort ?? null,
    };
    history.replaceState(null, "", location.pathname);
    prefs.set("lastSession", null);
    this.thread.replaceChildren(this.hero());
    this.composer.setRunning(false);
    this.paintTopbar();
    this.renderSessions();
    this.panel.render();
    if (innerWidth < 760) this.toggleSidebar(false);
    this.composer.focus();
  }

  hero() {
    const ws = this.session ? this.session.workspace : this.draft.workspace;
    const recent = this.sessions.filter((x) => x.workspace === ws && x.id !== this.session?.id).slice(0, 4);
    const starter = (title, text) => h("button.start-item", { onclick: () => { this.composer.value = text; this.composer.focus(); } },
      h("span", { text: title }));
    return h("div.hero",
      h("div.hero-head",
        h("button.hero-project", { title: "Choose another folder", onclick: () => !this.session && this.chooseWorkspace() },
          h("span", { text: basename(ws) }), !this.session ? h("span.hero-switch", { html: icon("chevronDown", 16) }) : null),
        h("div.hero-path", { text: ws })),
      h("div.hero-cols",
        h("div.hero-col",
          h("div.hero-label", { text: "Start with" }),
          SUGGESTIONS.map((x) => starter(x.title, x.text))),
        h("div.hero-col",
          h("div.hero-label", { text: recent.length ? "Recent here" : "How it works" }),
          recent.length
            ? recent.map((x) => h("button.start-item", { onclick: () => this.openSession(x.id) },
              h("span.start-time", { text: relTime(x.updated) }), h("span", { text: x.title || "Untitled" })))
            : [h("p.hero-note", { text: "The agent reads and edits files in this folder, and runs Python for everything else: shell commands, tests, your skills and MCP servers." }),
              h("div.hero-keys", { html: `<kbd>@</kbd><span>Mention a file</span><kbd>/</kbd><span>Run a command</span><kbd>${modKey} K</kbd><span>Search sessions and commands</span>` })])));
  }

  async chooseWorkspace() {
    const path = await pickFolder(this.draft?.workspace || this.config.workspace, this.sessions.map((s) => s.workspace));
    if (!path) return;
    rememberWorkspace(path);
    this.showDraft(path);
  }

  async ensureSession() {
    if (this.session) return this.session.id;
    const info = await post("/api/sessions", { workspace: this.draft.workspace, model: this.draft.model, effort: this.draft.effort });
    rememberWorkspace(info.workspace);
    await this.openSession(info.id, { keepThread: true });
    return info.id;
  }

  async openSession(id, { keepThread = false, quiet = false } = {}) {
    this.detach();
    this.afterDone = null;
    let info;
    try { info = await get(`/api/sessions/${id}`); }
    catch (err) { toast(err.message, "error"); return; }
    this.session = info;
    this.turn = null;
    prefs.set("lastSession", id);
    history.replaceState(null, "", `#${id}`);
    const lastUsage = [...info.messages].reverse().find((m) => m.role === "assistant" && m.usage);
    this.ctxUsed = lastUsage ? (lastUsage.usage.input_tokens || 0) + (lastUsage.usage.cache_read_tokens || 0) + (lastUsage.usage.cache_write_tokens || 0) : 0;
    if (!keepThread) {
      this.thread.replaceChildren();
      if (info.messages.length) {
        if (info.summary) this.thread.append(h("div.compacted-banner", ico("layers", 14), h("span", { text: "Earlier history was compacted into a summary" }),
          h("button.link", { text: "View", onclick: () => { this.togglePanel(true); this.panel.show("context"); } })));
        this.turn = renderHistory(this.thread, info.messages, {
          running: info.running, onRetry: (t) => this.send(t), onEdit: (t) => { this.composer.value = t; this.composer.focus(); },
          onRewind: (turn, text) => this.rewindTo(turn, text),
        });
        const lastUser = [...info.messages].reverse().find((m) => m.role === "user" && !m.note);
        this.composer.lastSent = lastUser?.content;
      } else this.thread.replaceChildren(this.hero());
    }
    this.seq = info.last_seq || 0;
    this.setRunning(info.running, info.external);
    if (info.external) this.watchExternal(id, info.messages.length);
    else if (info.running) this.attach(id, this.seq);
    this.paintTopbar();
    this.renderSessions();
    this.panel.updateBadge();
    this.panel.render();
    if (quiet) return;  // a background refresh: leave focus, sidebar and scroll alone
    if (innerWidth < 760) this.toggleSidebar(false);
    requestAnimationFrame(() => this.scrollBottom(true));
    this.composer.focus();
  }

  /** Another process (e.g. a subagent server started by Codex) is running this session:
   *  there is no event stream here, so re-read it until it finishes. */
  watchExternal(id, count) {
    clearTimeout(this.externalTimer);
    this.externalTimer = setTimeout(async () => {
      if (this.session?.id !== id) return;
      let info;
      try { info = await get(`/api/sessions/${id}`); } catch { return this.watchExternal(id, count); }
      if (this.session?.id !== id) return;
      if (info.messages.length === count && info.external) return this.watchExternal(id, count);
      const nearBottom = this.scroller.scrollHeight - this.scroller.scrollTop - this.scroller.clientHeight < 80;
      const top = this.scroller.scrollTop;
      await this.openSession(id, { quiet: true });
      requestAnimationFrame(() => { if (nearBottom) this.scrollBottom(true); else this.scroller.scrollTop = top; });
      if (!info.external) this.loadSessions();  // the run ended: clear the sidebar spinner
    }, 2000);
  }

  async reloadSession() {
    if (!this.session) return;
    const info = await get(`/api/sessions/${this.session.id}`);
    Object.assign(this.session, info);
    this.panel.render();
  }

  // ------------------------------------------------------------ topbar

  currentModel() { return this.session ? this.session.model : this.draft?.model; }
  currentEffort() { return (this.session ? this.session.effort : this.draft?.effort) || null; }

  paintTopbar() {
    const s = this.session;
    $("#tb-title").textContent = s ? (s.title || "New session") : "New session";
    $("#tb-title").classList.toggle("editable", !!s);
    const ws = s ? s.workspace : this.draft?.workspace || "";
    $("#tb-workspace").textContent = basename(ws);
    $("#tb-workspace").title = ws;
    const br = $("#tb-branch");
    br.hidden = !(s && s.git_branch);
    if (s && s.git_branch) br.replaceChildren(ico("gitBranch", 12), h("span", { text: s.git_branch }));
    const backend = this.session?.backend || backendOf(this.currentModel());
    const pill = $("#model-pill");
    pill.replaceChildren(h("span.backend-badge", { text: backend }), h("span", { text: modelName(this.currentModel(), this.models) }));
    pill.insertAdjacentHTML("beforeend", icon("chevronDown", 12));
    pill.title = `Model ${this.currentModel()}, served by ${backendLabel(backend)}. Click to change the model or backend.`;
    this.paintEffort();
    this.paintCtx();
    $("#composer-foot").textContent = "";
  }

  paintCtx() {
    const btn = $("#ctx-btn");
    const win = this.session?.context_window;
    if (!this.session || !win) { btn.hidden = true; return; }
    btn.hidden = false;
    const pct = Math.min(100, (100 * this.ctxUsed) / win);
    const level = pct > 80 ? "hot" : pct > 55 ? "warm" : "";
    btn.replaceChildren(
      h("span.ctx-meter", { class: level }, h("i", { style: { width: `${Math.max(pct, 1.5)}%` } })),
      h("span.ctx-num", { text: `${fmtTokens(this.ctxUsed)} / ${fmtTokens(win)}` }));
    btn.title = `Context window: ${fmtTokens(this.ctxUsed)} of ${fmtTokens(win)} tokens used (${pct.toFixed(1)}%). Old tool output is pruned at 55%, history is compacted at 80%.`;
  }

  moreMenu(anchor) {
    const s = this.session;
    menu(anchor, [
      { label: "Export as Markdown", icon: "download", run: () => s && this.exportSession(s.id) },
      { label: "Compact conversation", icon: "layers", run: () => this.compact() },
      { label: "Restart Python kernel", icon: "power", run: () => this.restartKernel() },
      { label: "Copy session ID", icon: "copy", run: () => s && copyText(s.id) },
      "-",
      { label: "Settings", icon: "sliders", run: () => this.openSettings() },
      { label: "Delete session", icon: "trash", danger: true, run: () => s && this.deleteSession(s) },
    ]);
  }

  pickModel(anchor, onSelect, selected) {
    if (!this.models.length) get("/api/models").then((m) => { this.models = m; }).catch(() => {});
    const refresh = async () => {
      this.models = await get("/api/models?refresh=true");  // re-ask every backend
      this.paintTopbar();
      return this.models;
    };
    openModelPicker(anchor, this.models, selected, onSelect, refresh);
  }

  // Levels the current model accepts (from the server), else every level.
  supportedEfforts() {
    if (Array.isArray(this.session?.efforts)) return this.session.efforts;
    const model = this.models.find((m) => sameModel(m.id, this.currentModel()));
    if (Array.isArray(model?.efforts)) return model.efforts;
    return this.config.efforts || [];
  }

  // The level actually sent: the chosen one if supported, else the nearest one below.
  effectiveEffort() {
    const all = this.config.efforts || [], levels = this.supportedEfforts(), want = this.currentEffort();
    if (!want || !levels.length) return null;
    if (levels.includes(want)) return want;
    const below = levels.filter((l) => all.indexOf(l) <= all.indexOf(want));
    return below.length ? below[below.length - 1] : levels[0];
  }

  paintEffort() {
    const all = this.config.efforts || [];
    const levels = this.supportedEfforts(), want = this.currentEffort(), sent = this.effectiveEffort();
    const pill = $("#effort-pill");
    pill.hidden = !levels.length && !want; // this model has no effort setting
    const rank = sent ? all.indexOf(sent) + 1 : 0;
    const dots = all.map((_, i) => `<i class="${i < rank ? "on" : ""}"></i>`).join("");
    pill.innerHTML = `<span class="effort-dots">${dots}</span><span>${sent || "effort"}</span>` + icon("chevronDown", 12);
    pill.title = !levels.length ? "This model has no reasoning-effort setting."
      : want && sent !== want ? `Reasoning effort: ${want} isn't available for this model, so ${sent} is sent.`
      : sent ? `Reasoning effort: ${sent}. Higher thinks longer and costs more.`
      : "Reasoning effort: the provider's default. Click to choose a level.";
  }

  pickEffort(anchor) {
    const current = this.currentEffort(), levels = this.supportedEfforts();
    const notes = { low: "fastest, cheapest", medium: "balanced", high: "thorough", xhigh: "coding and agents", max: "hardest problems" };
    if (!levels.length) return toast("This model has no reasoning-effort setting", "warn");
    menu(anchor, [
      { label: "Default", desc: "provider decides", checked: !current, run: () => this.setEffort(null) },
      "-",
      ...levels.map((level) => ({
        label: level, desc: notes[level] || "", checked: this.effectiveEffort() === level && !!current,
        run: () => this.setEffort(level),
      })),
    ], { align: "left" });
  }

  async setEffort(level) {
    level = level ? String(level).toLowerCase() : null;
    if (level && !(this.config.efforts || []).includes(level)) {
      return toast(`Effort must be default or one of: ${(this.config.efforts || []).join(", ")}`, "error");
    }
    if (this.session) {
      let res;
      try { res = await post(`/api/sessions/${this.session.id}/effort`, { effort: level }); } catch (err) { return toast(err.message, "error"); }
      Object.assign(this.session, { effort: level, efforts: res.efforts, effective_effort: res.effective_effort });
    } else this.draft.effort = level;
    this.paintTopbar();
    const sent = this.effectiveEffort();
    toast(!level ? "Effort: provider default"
      : sent !== level ? `Effort: ${level} isn't available for this model; sending ${sent || "nothing"}`
      : `Effort: ${level}${this.running ? " (from the next step)" : ""}`);
  }

  async setModel(id) {
    rememberModel(id);
    if (this.session) {
      let res;
      try { res = await post(`/api/sessions/${this.session.id}/model`, { model: id }); } catch (err) { return toast(err.message, "error"); }
      this.session.model = id;
      this.session.backend = res.backend;
      const info = await get(`/api/sessions/${this.session.id}`).catch(() => null);  // the switch itself worked
      if (info) Object.assign(this.session, { context_window: info.context_window, efforts: info.efforts, effective_effort: info.effective_effort });
      if (res.warning) { this.paintTopbar(); return toast(res.warning, "warn"); }
    } else this.draft.model = id;
    this.paintTopbar();
    toast(`Model: ${modelName(id, this.models)} · via ${backendLabel(backendOf(id))}`);
  }

  // ------------------------------------------------------------ running

  async send(text, images = []) {
    if (!text.trim()) return;
    this.composer.lastSent = text;
    if (!this.session) {
      this.thread.replaceChildren();
      try { await this.ensureSession(); } catch (err) { toast(err.message, "error"); return; }
    }
    const sid = this.session.id;
    if (this.session.external) return toast("This session is running in another ToolLoom process; wait for it to finish", "warn");
    // A rewound message's images ({media_type, data}) go with the next send here.
    if (this.rewoundImages?.sid === sid) images = [...this.rewoundImages.images, ...images];
    this.rewoundImages = null;
    if (this.running) {
      const bubble = userBubble(text, { queued: true, images: this.imageUrls(sid, images) });
      bubble.classList.add("pending-steer");
      this.thread.append(bubble);
      this.scrollBottom(true);
      let res;
      try { res = await post(`/api/sessions/${sid}/messages`, { text, images }); } catch (err) { bubble.remove(); toast(err.message, "error"); return; }
      if (this.session?.id !== sid) return;
      if (res.started) {
        // The run was already ending, so the server ran this as the next turn: show it
        // once the old run's stream has delivered its last events.
        this.whenIdle(() => this.beginQueued(sid, bubble, text, images));
      } else if (!this.es) this.attach(sid, this.seq);
      return;
    }
    this.thread.querySelector(".hero")?.remove();
    if (!this.session.title) {
      this.session.title = text.replace(/\s+/g, " ").slice(0, 80);
      this.paintTopbar();
    }
    const bubble = userBubble(text, { images: this.imageUrls(sid, images), onEdit: (t) => { this.composer.value = t; this.composer.focus(); } });
    this.thread.append(bubble);
    this.turn = new TurnView({ live: true, onRetry: () => this.send(text, images) });
    this.thread.append(this.turn.el);
    this.expectUserEcho = true;
    this.setRunning(true);
    this.scrollBottom(true);
    try {
      const res = await post(`/api/sessions/${sid}/messages`, { text, images });
      if (this.session?.id !== sid) return;
      if (res.started) { this.seq = 0; this.attach(sid, 0); }
      else if (res.steered) {
        // A run started elsewhere (another tab) meanwhile: the message is queued into it.
        this.turn.el.remove();
        this.turn = null;
        this.expectUserEcho = false;
        markQueued(bubble);
        if (!this.es) { this.seq = 0; this.attach(sid, 0); }
      }
    } catch (err) {
      this.turn.error(err.message);
      this.turn.finish({});
      this.setRunning(false);
    }
  }

  /** Run `fn` once the attached run's stream has ended (now, if none is attached). */
  whenIdle(fn) {
    if (this.running && this.es) this.afterDone = fn;
    else fn();
  }

  /** A queued message the server started as a new turn: un-queue it, follow the run. */
  beginQueued(sid, bubble, text, images) {
    if (this.session?.id !== sid) return;
    if (this.turn?.live) this.turn.finish({ showFooter: false });
    unqueue(bubble);
    this.thread.append(bubble);
    this.turn = new TurnView({ live: true, onRetry: () => this.send(text, images) });
    this.thread.append(this.turn.el);
    this.expectUserEcho = true;
    this.setRunning(true);
    this.seq = 0;
    this.attach(sid, 0);
    this.scrollBottom(true);
  }

  /** Workspace-relative image paths → thumbnail sources served by the raw-file endpoint. */
  imageUrls(sid, paths) {
    // A path in the workspace, or an inline {media_type, data} image (shown as is).
    return paths.map((path) => (typeof path === "string" ? { url: `/api/sessions/${sid}/raw?path=${encodeURIComponent(path)}` } : path));
  }

  stop() {
    if (this.session?.external && this.running) return toast("This run belongs to another ToolLoom process (e.g. a subagent server); stop it there", "warn");
    if (this.session && this.running) post(`/api/sessions/${this.session.id}/stop`).catch(() => {});
  }

  attach(sid, after) {
    this.detach();
    const es = new EventSource(`/api/sessions/${sid}/stream?after=${after}`);
    es.onmessage = (m) => { if (this.session?.id === sid) this.onEvent(JSON.parse(m.data)); };
    es.onerror = () => {
      es.close();
      if (this.es === es) this.es = null;
      // A queued message already started the next run: the old stream is gone.
      if (this.afterDone) { const next = this.afterDone; this.afterDone = null; return next(); }
      if (this.running && this.session?.id === sid) setTimeout(() => { if (this.running && this.session?.id === sid && !this.es) this.attach(sid, this.seq); }, 1200);
    };
    this.es = es;
  }

  detach() { if (this.es) { this.es.close(); this.es = null; } }

  pendingBubble(text) {
    return [...this.thread.querySelectorAll(".pending-steer")].find((b) => b.dataset.text === text);
  }

  onEvent(ev) {
    this.seq = ev.seq + 1;
    const opensTurn = ev.type === "user" && !ev.steered && !this.expectUserEcho;  // makes its own view
    if (!this.turn && ev.type !== "done" && !opensTurn) { this.turn = new TurnView({ live: true }); this.thread.append(this.turn.el); }
    const t = this.turn;
    switch (ev.type) {
      case "user":
        if (ev.steered) {
          const pending = this.pendingBubble(ev.content);
          if (pending) { unqueue(pending); this.thread.append(pending); }
          else this.thread.append(userBubble(ev.content, { images: ev.images }));
          t.finish({ showFooter: false });
          this.turn = new TurnView({ live: true });
          this.thread.append(this.turn.el);
        } else if (this.expectUserEcho) {
          this.expectUserEcho = false;
        } else {
          const pending = this.pendingBubble(ev.content);  // a queued message run as a turn
          if (pending) { unqueue(pending); this.thread.append(pending); }
          else this.thread.append(userBubble(ev.content, { images: ev.images }));
          if (this.turn?.live) this.turn.finish({ showFooter: false });
          this.turn = new TurnView({ live: true });
          this.thread.append(this.turn.el);
        }
        break;
      case "reasoning_delta": t.reasoningDelta(ev.text); break;
      case "text_delta": t.textDelta(ev.text); break;
      case "tool_call_delta": t.toolDelta(ev.id, ev.name); break;
      case "tool_start": t.toolStart(ev.id, ev.name, ev.arguments); break;
      case "tool_result":
        t.toolResult(ev.id, ev.name, ev.content, ev.is_error, ev.duration_ms, ev.images);
        this.panel.refreshSoon();
        break;
      case "assistant":
        t.assistant(ev.message);
        if (this.session) {
          this.session.messages.push(ev.message);
          if (ev.context_tokens) { this.ctxUsed = ev.context_tokens; this.session.context_window = ev.context_window || this.session.context_window; this.paintCtx(); }
        }
        break;
      case "compaction":
        t.notice(ev.auto ? "Context was getting full — older history was compacted" : "Conversation compacted", "compact", ev.summary);
        if (this.session) this.session.summary = ev.summary;
        break;
      case "title":
        if (this.session) { this.session.title = ev.title; this.paintTopbar(); document.title = `${ev.title} — ToolLoom`; }
        this.sessions = this.sessions.map((x) => x.id === this.session?.id ? { ...x, title: ev.title } : x);
        this.renderSessions();
        break;
      case "notice": t.notice(ev.text, "info"); break;
      case "checkpoint":
        if (ev.files?.length) t.notice(`${ev.files.length} file${ev.files.length === 1 ? "" : "s"} changed · /undo puts ${ev.files.length === 1 ? "it" : "them"} back`, "info");
        break;
      case "error": t.error(ev.message); break;
      case "done":
        if (t) { t.durationMs = Date.now() - t.started; t.finish({ stopReason: ["end_turn", "stop_sequence", "error"].includes(ev.stop_reason) ? null : ev.stop_reason, isLast: true }); }
        this.thread.querySelectorAll(".turn-foot .mini-btn[title=Retry]").forEach((b, i, all) => { if (i < all.length - 1) b.remove(); });
        this.setRunning(false);
        this.detach();
        this.notifyDone(ev.stop_reason);
        this.afterRun();
        if (this.afterDone) { const next = this.afterDone; this.afterDone = null; next(); }
        break;
    }
    this.scrollBottom();
  }

  async afterRun() {
    await this.loadSessions();
    if (this.session) {
      try {
        const info = await get(`/api/sessions/${this.session.id}`);
        this.session = { ...this.session, ...info };
        this.paintTopbar();
        this.panel.updateBadge();
        this.panel.render();
      } catch { /* ignore */ }
    }
  }

  setRunning(on, external = false) {
    this.running = on;
    this.composer.setRunning(on, external);
    document.title = on ? "● Working — ToolLoom" : (this.session?.title ? `${this.session.title} — ToolLoom` : "ToolLoom");
    this.renderSessions();
  }

  notifyDone(reason) {
    if (!document.hidden || !prefs.get("notify", false) || !("Notification" in window) || Notification.permission !== "granted") return;
    const n = new Notification("ToolLoom", { body: `${this.session?.title || "Session"} — ${reason === "end_turn" ? "done" : reason}`, icon: "/static/favicon.svg" });
    n.onclick = () => { window.focus(); n.close(); };
  }

  async compact(focus = "", btn) {
    if (!this.session) return;
    if (this.running) return toast("Wait for the agent to finish first", "warn");
    if (btn) { btn.disabled = true; btn.textContent = "Compacting…"; }
    try {
      const r = await post(`/api/sessions/${this.session.id}/compact`, { focus: focus || null });
      toast(r.compacted ? "Conversation compacted" : "Nothing to compact yet");
      if (r.compacted) await this.openSession(this.session.id);
    } catch (err) { toast(err.message, "error"); }
    finally { if (btn) { btn.disabled = false; btn.textContent = "Compact conversation"; } }
  }

  // ------------------------------------------------------------ undo, redo, rewind

  restorePlan(r) {
    const marks = { restore: "~", create: "+", delete: "−" };
    return [
      r.changes.length
        ? h("ul", r.changes.map((c) => h("li", h("code", { text: `${marks[c.action]} ${c.path}` }))))
        : h("p.muted", { text: "No files to put back." }),
      r.drift.length ? h("p", { text: `⚠ Edited since the agent changed them; those edits will be lost: ${r.drift.join(", ")}` }) : null,
      ...r.warnings.map((w) => h("p.muted", { text: w })),
    ];
  }

  async restoreFiles(kind) {  // "undo" or "redo"
    if (!this.session) return;
    if (this.running) return toast("Wait for the agent to finish first", "warn");
    const url = `/api/sessions/${this.session.id}/${kind}`;
    let r;
    try { r = await post(url, { preview: true }); } catch (err) { return toast(err.message, "error"); }
    if (!r.changes.length) return toast("No files to put back");
    modal({
      title: kind === "undo" ? "Undo the last turn's file changes" : "Re-apply the undone changes",
      body: h("div", h("p.muted", { text: kind === "undo" ? "The conversation stays; the agent is told the files were put back." : "These files go back to how they were before the undo." }), ...this.restorePlan(r)),
      actions: [{ label: "Cancel", value: null }, {
        label: kind === "undo" ? "Undo" : "Redo", kind: "primary", run: async (close) => {
          close();
          try {
            const res = await post(url, { expect: r.changes });
            toast(res.failed.length ? `Not put back: ${res.failed.join("; ")}` : kind === "undo" ? "Files put back" : "Changes re-applied", res.failed.length ? "warn" : "info");
            await this.openSession(this.session.id);
          }
          catch (err) { toast(err.message, "error"); }
        },
      }],
    });
  }

  async rewindTo(turn, text) {
    if (!this.session) return;
    if (this.running) return toast("Wait for the agent to finish first", "warn");
    const url = `/api/sessions/${this.session.id}/rewind`;
    let r;
    try { r = await post(url, { turn, preview: true }); } catch (err) { return toast(err.message, "error"); }
    const go = (conversation, files) => async (close) => {
      close();
      try {
        const res = await post(url, { turn, conversation, files, expect: r.changes });
        await this.openSession(this.session.id);
        // Its images go with the next message sent in this session.
        const imgs = conversation ? res.images || [] : [];
        this.rewoundImages = imgs.length ? { sid: this.session.id, images: imgs } : null;
        if (conversation) { this.composer.value = res.text; this.composer.focus(); }
        const withImages = imgs.length ? ` (${imgs.length} image${imgs.length === 1 ? "" : "s"} re-attached)` : "";
        if (res.failed.length) toast(`Not put back: ${res.failed.join("; ")}`, "warn", 8000);
        else toast(conversation ? `Rewound: your message is back in the box to edit and send${withImages}` : "Files put back");
      } catch (err) { toast(err.message, "error"); }
    };
    const files = r.changes.length > 0;
    const short = (text || "").length > 120 ? `${text.slice(0, 120)}…` : text;
    modal({
      title: "Rewind to before this message",
      body: h("div",
        h("p.muted", { text: `“${short}” and everything after it is set aside (it stays in the session file). The Python kernel keeps running.` }),
        files ? h("p", { text: "Files the agent changed since then:" }) : null,
        ...this.restorePlan(r)),
      actions: [
        { label: "Cancel", value: null },
        files ? { label: "Files only", run: go(false, true) } : null,
        { label: files ? "Conversation only" : "Rewind conversation", kind: files ? "" : "primary", run: go(true, false) },
        files ? { label: "Conversation & files", kind: "primary", run: go(true, true) } : null,
      ].filter(Boolean),
    });
  }

  async restartKernel() {
    if (!this.session) return;
    try { await post(`/api/sessions/${this.session.id}/kernel/restart`); } catch (err) { return toast(err.message, "error"); }
    toast("Python kernel restarted — state cleared");
  }

  async exportSession(id) {
    let info;
    try { info = id === this.session?.id ? this.session : await get(`/api/sessions/${id}`); } catch (err) { return toast(err.message, "error"); }
    const lines = [`# ${info.title || "ToolLoom session"}`, "", `- Workspace: \`${info.workspace}\``, `- Model: \`${info.model}\``, `- Effort: ${info.effective_effort || "default"}`, ""];
    for (const m of info.messages) {
      if (m.role === "user") lines.push("## You", "", m.content || "", "");
      else if (m.role === "assistant") {
        if (m.content) lines.push("## ToolLoom", "", m.content, "");
        for (const c of m.tool_calls || []) {
          const body = c.name === "python" ? "```python\n" + (c.arguments.code || "") + "\n```" : "```json\n" + JSON.stringify(c.arguments, null, 2) + "\n```";
          lines.push(`**Tool: ${c.name}**`, "", body, "");
        }
      } else if (m.role === "tool") {
        lines.push(`<details><summary>Result${m.is_error ? " (error)" : ""}</summary>`, "", "```", (m.content || "").slice(0, 20000), "```", "", "</details>", "");
      }
    }
    download(`${(info.title || "session").replace(/[^\w-]+/g, "-").slice(0, 60)}.md`, lines.join("\n"));
  }

  openSettings(tab) { openSettings(this, tab); }

  // ------------------------------------------------------------ commands, palette, keys

  slashCommands() {
    return [
      { name: "/compact", desc: "Summarise older history now", icon: "layers", run: (arg) => this.compact(arg) },
      { name: "/undo", desc: "Put back the files the last turn changed", icon: "rewind", run: () => this.restoreFiles("undo") },
      { name: "/redo", desc: "Re-apply what /undo put back", icon: "refresh", run: () => this.restoreFiles("redo") },
      { name: "/model", desc: "Switch model", icon: "cpu", run: () => this.pickModel($("#model-pill"), (id) => this.setModel(id), this.currentModel()) },
      { name: "/effort", desc: "Set reasoning effort (low … max)", icon: "zap", run: (arg) => (arg ? this.setEffort(arg === "default" ? null : arg) : this.pickEffort($("#effort-pill"))) },
      { name: "/new", desc: "Start a new session", icon: "plus", run: () => this.showDraft() },
      { name: "/folder", desc: "Choose a workspace for a new session", icon: "folder", run: () => this.chooseWorkspace() },
      { name: "/changes", desc: "Show files changed in this session", icon: "diff", run: () => { this.togglePanel(true); this.panel.show("changes"); } },
      { name: "/files", desc: "Browse workspace files", icon: "folderOpen", run: () => { this.togglePanel(true); this.panel.show("files"); } },
      { name: "/tools", desc: "MCP servers, skills and toolbox", icon: "plug", run: () => { this.togglePanel(true); this.panel.show("tools"); } },
      { name: "/mcp", desc: "Add or manage MCP servers", icon: "plug", run: () => this.openSettings("mcp") },
      { name: "/export", desc: "Download this session as Markdown", icon: "download", run: () => this.session && this.exportSession(this.session.id) },
      { name: "/restart", desc: "Restart the Python kernel", icon: "power", run: () => this.restartKernel() },
      { name: "/help", desc: "Keyboard shortcuts", icon: "keyboard", run: () => this.openSettings("shortcuts") },
    ];
  }

  paletteActions() {
    return [
      { label: "New session", icon: "plus", hint: `${modKey} ⇧ O`, run: () => this.showDraft() },
      { label: "New session in folder…", icon: "folder", keywords: "workspace open", run: () => this.chooseWorkspace() },
      { label: "Switch model…", icon: "cpu", run: () => this.pickModel($("#model-pill"), (id) => this.setModel(id), this.currentModel()) },
      { label: "Set reasoning effort…", icon: "zap", keywords: "thinking reasoning effort", run: () => this.pickEffort($("#effort-pill")) },
      { label: "Add MCP server…", icon: "plug", keywords: "mcp server connect", run: () => this.openSettings("mcp") },
      { label: "Show changes", icon: "diff", keywords: "diff git", run: () => { this.togglePanel(true); this.panel.show("changes"); } },
      { label: "Browse files", icon: "folderOpen", run: () => { this.togglePanel(true); this.panel.show("files"); } },
      { label: "Context usage", icon: "layers", run: () => { this.togglePanel(true); this.panel.show("context"); } },
      { label: "Compact conversation", icon: "layers", run: () => this.compact() },
      { label: "Undo the last turn's file changes", icon: "rewind", keywords: "undo revert checkpoint", run: () => this.restoreFiles("undo") },
      { label: "Redo undone file changes", icon: "refresh", keywords: "redo checkpoint", run: () => this.restoreFiles("redo") },
      { label: "Export as Markdown", icon: "download", run: () => this.session && this.exportSession(this.session.id) },
      { label: "Restart Python kernel", icon: "power", run: () => this.restartKernel() },
      { label: "Toggle theme", icon: "sun", keywords: "dark light", run: () => this.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark") },
      { label: "Toggle sidebar", icon: "panelLeft", hint: `${modKey} B`, run: () => this.toggleSidebar() },
      { label: "Toggle inspector", icon: "panelRight", hint: `${modKey} J`, run: () => this.togglePanel() },
      { label: "Settings", icon: "sliders", run: () => this.openSettings() },
      { label: "Keyboard shortcuts", icon: "keyboard", run: () => this.openSettings("shortcuts") },
    ];
  }

  bindKeys() {
    document.addEventListener("keydown", (e) => {
      const mod = e.metaKey || e.ctrlKey;
      const typing = /INPUT|TEXTAREA/.test(document.activeElement?.tagName) || document.activeElement?.isContentEditable;
      if (mod && e.key.toLowerCase() === "k") { e.preventDefault(); openPalette(this); }
      else if (mod && e.key.toLowerCase() === "b") { e.preventDefault(); this.toggleSidebar(); }
      else if (mod && e.key.toLowerCase() === "j") { e.preventDefault(); this.togglePanel(); }
      else if (mod && e.shiftKey && e.key.toLowerCase() === "o") { e.preventDefault(); this.showDraft(); }
      else if (e.key === "Escape" && this.running && !typing && !document.querySelector("dialog[open]")) this.stop();
      else if (e.key === "/" && !typing && !document.querySelector("dialog[open]")) { e.preventDefault(); this.composer.focus(); }
    });
  }

  bindScroll() {
    this.stick = true;
    this.scroller.addEventListener("scroll", () => {
      this.stick = this.nearBottom();
      $("#jump").hidden = this.stick;
    });
  }

  nearBottom() {
    const s = this.scroller;
    return s.scrollHeight - s.scrollTop - s.clientHeight < 160;
  }

  scrollBottom(force = false) {
    if (force || this.stick) {
      this.scroller.scrollTop = this.scroller.scrollHeight;
      $("#jump").hidden = true;
    }
  }
}

export function applyWidth(mode) {
  const w = { normal: "820px", wide: "1080px", full: "100%" }[mode] || "1080px";
  document.documentElement.style.setProperty("--thread-w", w);
}
applyWidth(prefs.get("width", "wide"));

const app = new App();
window.toolloom = app;
app.init().catch((err) => { console.error(err); toast(`Failed to start: ${err.message}`, "error", 8000); });
