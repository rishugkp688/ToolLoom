// How each tool call is presented: icon, verb, target, stats and an expandable body.
import { h, ico, fmtDuration, langOf, copyText, imageStrip } from "./util.js";
import { icon } from "./icons.js";
import { lineDiff, diffStats, numberRows, diffView, codeView } from "./diff.js";
import { highlightLines } from "./highlight.js";

function lineCount(text) {
  if (!text) return 0;
  const n = text.split("\n").length;
  return text.endsWith("\n") ? n - 1 : n;
}

function shellCommand(code) {
  const m = String(code || "").trim().match(/^(?:\w+\s*=\s*)?sh\(\s*(?:r|f)?("""|'''|"|')([\s\S]*?)\1\s*(?:,[^)]*)?\)\s*(?:\.\w+)?$/);
  return m ? m[2] : null;
}

export function mcpCalls(code) {
  const seen = new Set();
  for (const m of String(code || "").matchAll(/mcp\.(\w+)\.(\w+)\s*\(/g)) seen.add(`${m[1]}.${m[2]}`);
  return [...seen];
}

function firstLine(code) {
  const lines = String(code || "").split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
  return lines[0] || "";
}

export function describe(name, args = {}) {
  switch (name) {
    case "read":
      return { icon: "fileText", verb: "Read", ing: "Reading", target: args.path || "",
        sub: args.offset > 1 ? `from line ${args.offset}` : "" };
    case "write": {
      const n = lineCount(args.content || "");
      return { icon: "filePlus", verb: "Wrote", ing: "Writing", target: args.path || "", stats: { add: n, del: 0 } };
    }
    case "edit": {
      const s = diffStats(lineDiff(args.old_string || "", args.new_string || ""));
      return { icon: "pencil", verb: "Edited", ing: "Editing", target: args.path || "", stats: s };
    }
    case "python": {
      const cmd = shellCommand(args.code);
      if (cmd !== null) return { icon: "terminal", verb: "Ran", ing: "Running", target: `$ ${cmd}`, mono: true };
      const skill = String(args.code || "").match(/save_skill\(\s*(?:name\s*=\s*)?["']([\w-]+)/);
      if (skill) return { icon: "book", verb: "Saved skill", ing: "Saving skill", target: skill[1], mono: true };
      const job = String(args.code || "").match(/\bbg\(\s*(?:r|f)?("|')(.*?)\1/);
      if (job) return { icon: "zap", verb: "Started", ing: "Starting", target: `${job[2]} (background)`, mono: true };
      const calls = mcpCalls(args.code);
      if (calls.length) return { icon: "plug", verb: "Code Mode", ing: "Code Mode", target: calls.map((c) => `mcp.${c}`).join(", "), mono: true, calls };
      return { icon: "code", verb: "Ran Python", ing: "Running Python", target: firstLine(args.code), mono: true };
    }
    default: {
      const [server, tool] = name.includes("__") ? name.split("__", 2) : ["", name];
      return { icon: "plug", verb: server || "Tool", ing: server || "Calling", target: tool, mono: true };
    }
  }
}

/** Strip the `N<TAB>` prefixes the read tool adds; return {start, text, note}. */
function parseNumbered(out) {
  const lines = String(out || "").split("\n");
  let note = "";
  if (lines.length && /^\[lines \d+-\d+ of \d+\]$/.test(lines[lines.length - 1])) note = lines.pop();
  const m = lines.length && lines[0].match(/^(\d+)\t/);
  if (!m) return null;
  return { start: +m[1], text: lines.map((l) => l.replace(/^\d+\t/, "")).join("\n"), note };
}

function section(label, content, actions) {
  return h("div.tb-sec", h("div.tb-sec-head", h("span", { text: label }), actions || null), content);
}

function copyBtn(text) {
  return h("button.mini-btn", { title: "Copy", html: icon("copy", 13), onclick: (e) => { e.stopPropagation(); copyText(text); } });
}

function outputBlock(text, isError) {
  const pre = h("pre.output", { class: isError ? "is-error" : "" });
  const lines = String(text || "").split("\n");
  const MAX = 300;
  const render = (all) => {
    pre.textContent = all || lines.length <= MAX ? text : lines.slice(0, MAX).join("\n");
    if (!all && lines.length > MAX) {
      pre.append(h("button.cv-more", { text: `Show all ${lines.length} lines`, onclick: () => render(true) }));
    }
  };
  render(false);
  return pre;
}

export function renderBody(name, args = {}, result) {
  const out = result ? result.content : null;
  const isError = result && result.isError;
  const body = h("div.tool-body");
  if (name === "read") {
    const parsed = out && !isError ? parseNumbered(out) : null;
    if (parsed) {
      body.append(codeView(parsed.text, langOf(args.path), { start: parsed.start }));
      if (parsed.note) body.append(h("div.tb-note", { text: parsed.note }));
    } else if (out !== null) body.append(outputBlock(out, isError));
  } else if (name === "write") {
    body.append(section(args.path || "file", codeView(args.content || "", langOf(args.path)), copyBtn(args.content || "")));
    if (out !== null && isError) body.append(outputBlock(out, true));
  } else if (name === "edit") {
    const at = out && (out.match(/at line (\d+)/) || [])[1];
    const rows = numberRows(lineDiff(args.old_string || "", args.new_string || ""), at ? +at : 1);
    body.append(diffView(rows, langOf(args.path)));
    if (out !== null && isError) body.append(outputBlock(out, true));
  } else if (name === "python") {
    const cmd = shellCommand(args.code);
    if (cmd !== null) {
      body.append(h("div.term", h("div.term-cmd", h("span.term-prompt", { text: "$" }), h("span", { text: cmd })),
        out !== null ? outputBlock(out, isError) : null));
    } else {
      const calls = mcpCalls(args.code);
      if (calls.length) {
        body.append(h("div.cm-calls", h("span.cm-label", { html: icon("plug", 12) + " Code Mode calls" }),
          calls.map((c) => h("code.cm-chip", { text: `mcp.${c}()` }))));
      }
      const code = h("pre.code-plain", { html: highlightLines(args.code || "", "python").join("\n") });
      body.append(section("Python", code, copyBtn(args.code || "")));
      if (out !== null) body.append(section(isError ? "Error" : "Output", outputBlock(out, isError), copyBtn(out)));
    }
  } else {
    body.append(section("Arguments", h("pre.code-plain", { html: highlightLines(JSON.stringify(args, null, 2), "json").join("\n") })));
    if (out !== null) body.append(section(isError ? "Error" : "Result", outputBlock(out, isError), copyBtn(out)));
  }
  if (result && result.images && result.images.length) body.append(imageStrip(result.images));
  if (out === null) body.append(h("div.tb-note.pending", { text: "Waiting for result…" }));
  return body;
}

export class ToolCard {
  constructor(id, name, { expand = false } = {}) {
    this.id = id;
    this.name = name;
    this.args = null;
    this.result = null;
    this.open = false;
    this.el = h("div.tool", { dataset: { status: "running" } });
    this.head = h("button.tool-head", { onclick: () => this.toggle() });
    this.el.append(this.head);
    this.autoExpand = expand;
    this.paint();
  }

  setArgs(args) { this.args = args || {}; this.paint(); }

  setResult(content, isError, ms, images) {
    this.result = { content, isError, ms, images: images || [] };
    this.el.dataset.status = isError ? "error" : "done";
    this.paint();
    if (isError && !this.open) this.toggle(true);
    else if (this.open) this.renderBody();
  }

  interrupted() {
    if (!this.result) { this.el.dataset.status = "error"; this.result = { content: "[interrupted]", isError: true }; this.paint(); }
  }

  paint() {
    const d = describe(this.name, this.args || {});
    const running = !this.result;
    const status = running ? h("span.braille.tool-run")
      : this.result.isError ? h("span.tool-state.err", { text: "failed" }) : null;
    const stats = d.stats && (d.stats.add || d.stats.del) ? h("span.tool-stats",
      d.stats.add ? h("span.add", { text: `+${d.stats.add}` }) : null,
      d.stats.del ? h("span.del", { text: `−${d.stats.del}` }) : null) : null;
    this.head.replaceChildren(
      h("span.tool-ico", { html: icon(d.icon, 13) }),
      h("span.tool-verb", { text: running ? d.ing : d.verb }),
      h("span.tool-target", { class: d.mono ? "mono" : "", text: this.args ? d.target : "", title: d.target }),
      d.sub ? h("span.tool-sub", { text: d.sub }) : null,
      h("span.tool-fill"),
      stats,
      this.result && this.result.ms !== undefined && this.result.ms !== null ? h("span.tool-time", { text: fmtDuration(this.result.ms) }) : null,
      status,
      h("span.tool-chev", { html: icon("chevronRight", 14) }),
    );
  }

  toggle(force) {
    this.open = force !== undefined ? force : !this.open;
    this.el.classList.toggle("open", this.open);
    if (this.open) this.renderBody();
    else if (this.bodyEl) { this.bodyEl.remove(); this.bodyEl = null; }
  }

  renderBody() {
    const body = renderBody(this.name, this.args || {}, this.result);
    if (this.bodyEl) this.bodyEl.replaceWith(body); else this.el.append(body);
    this.bodyEl = body;
  }
}

export { ico };
