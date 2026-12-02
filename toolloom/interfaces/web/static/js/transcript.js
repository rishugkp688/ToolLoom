// Conversation rendering: user bubbles and assistant turns (thinking, text, tool cards).
import { h, ico, fmtDuration, fmtTokens, copyText, prefs, imageStrip } from "./util.js";
import { icon } from "./icons.js";
import { renderMarkdown } from "./markdown.js";
import { ToolCard } from "./tools.js";

const CONTINUE = "[Your previous reply hit the output token limit";
const ATTACH_RE = /\n*\[Attached files?:\s*([^\]]+)\]\s*$/;

export function splitAttachments(text) {
  const m = String(text || "").match(ATTACH_RE);
  if (!m) return { text, files: [] };
  return { text: text.slice(0, m.index), files: m[1].split(",").map((s) => s.trim()).filter(Boolean) };
}

function mentionize(node, text) {
  const parts = String(text).split(/(@[\w./\\-]+[\w/])/g);
  for (const part of parts) {
    if (/^@[\w./\\-]+$/.test(part) && part.length > 1) node.append(h("span.mention", { text: part }));
    else if (part) node.append(document.createTextNode(part));
  }
}

export function userBubble(text, { queued = false, onEdit, onRewind, images } = {}) {
  const { text: body, files } = splitAttachments(text);
  const bubble = h("div.bubble");
  mentionize(bubble, body);
  const wrap = h("div.msg-user", { class: queued ? "queued" : "" },
    h("div.msg-user-inner",
      files.length ? h("div.bubble-files", files.map((f) => h("span.file-chip", ico("paperclip", 12), h("span", { text: f.split("/").pop() })))) : null,
      imageStrip(images),
      h("div.prompt-row", h("span.prompt-mark", { text: "›" }), bubble,
        h("div.msg-actions",
          h("button.mini-btn", { title: "Copy", html: icon("copy", 13), onclick: () => copyText(text) }),
          onEdit ? h("button.mini-btn", { title: "Edit & resend", html: icon("pencil", 13), onclick: () => onEdit(body) }) : null,
          onRewind ? h("button.mini-btn", { title: "Rewind to here", html: icon("rewind", 13), onclick: onRewind }) : null)),
      queued ? h("div.queued-note", ico("clock", 12), h("span", { text: "Queued — delivered at the next step" })) : null));
  wrap.dataset.text = text;
  return wrap;
}

export class TurnView {
  constructor({ live = false, onRetry } = {}) {
    this.live = live;
    this.onRetry = onRetry;
    this.started = Date.now();
    this.cards = {};
    this.outTokens = 0;
    this.lastCtx = null;
    this.model = null;
    this.provider = null; // the backend that answered
    this.texts = [];
    this.el = h("div.turn", { class: live ? "live" : "" },
      this.body = h("div.turn-body"));
    this.beginStep();
    if (live) this.setStatus("Thinking");
  }

  beginStep() {
    this.seg = null;
    this.reason = null;
    this.reasonStarted = null;
  }

  _group() {
    if (!this.group) {
      this.group = h("div.tool-group");
      this._insert(this.group);
    }
    return this.group;
  }

  _insert(node) {
    if (this.statusEl && this.statusEl.parentNode === this.body) this.body.insertBefore(node, this.statusEl);
    else this.body.append(node);
  }

  reasoningDelta(text) {
    if (!this.reason) {
      this.group = null;
      const det = h("details.thinking", { open: prefs.get("expandThinking", false) || undefined });
      const label = h("span.thinking-label", { text: "Thinking" });
      det.append(h("summary", h("span.thinking-chev", { html: icon("chevronRight", 12) }), label),
        this.reasonBody = h("div.thinking-body"));
      this.reason = { el: det, label, text: "" };
      this.reasonStarted = Date.now();
      if (this.live) label.classList.add("is-live");
      this._insert(det);
    }
    this.reason.text += text;
    this.reasonBody.textContent = this.reason.text;
  }

  _closeReasoning() {
    if (this.reason && this.reason.label.classList.contains("is-live")) {
      this.reason.label.classList.remove("is-live");
      const secs = Math.max(1, Math.round((Date.now() - this.reasonStarted) / 1000));
      this.reason.label.textContent = `Thought for ${secs}s`;
    }
  }

  textDelta(text) {
    this._closeReasoning();
    if (!this.seg) {
      this.group = null;
      this.seg = { el: h("div.md", { class: this.live ? "streaming" : "" }), text: "" };
      this._insert(this.seg.el);
    }
    this.seg.text += text;
    if (!this._raf) {
      this._raf = requestAnimationFrame(() => { this._raf = null; if (this.seg) renderMarkdown(this.seg.el, this.seg.text); });
    }
    this.setStatus(null);
  }

  card(id, name) {
    this._closeReasoning();
    if (!this.cards[id]) {
      if (this.seg) { this.seg.el.classList.remove("streaming"); this.seg = null; }
      const card = new ToolCard(id, name);
      this.cards[id] = card;
      this._group().append(card.el);
    }
    return this.cards[id];
  }

  toolDelta(id, name) { this.card(id, name); this.setStatus(null); }

  toolStart(id, name, args) {
    const c = this.card(id, name);
    c.setArgs(args);
    this.setStatus(null);
  }

  toolResult(id, name, content, isError, ms, images) {
    const c = this.card(id, name);
    c.setResult(content, isError, ms, images);
    if (this.live && !Object.values(this.cards).some((k) => !k.result)) this.setStatus("Thinking");
  }

  /** A completed assistant message (live `assistant` event or history). */
  assistant(m) {
    if (m.reasoning && !this.reason) this.reasoningDelta(m.reasoning);
    this._closeReasoning();
    if (this.reason && !this.live) this.reason.label.textContent = "Reasoning";
    if (m.content) {
      if (!this.seg) this.textDelta(m.content);
      this.seg.text = m.content;
      cancelAnimationFrame(this._raf); this._raf = null;
      renderMarkdown(this.seg.el, m.content);
      this.seg.el.classList.remove("streaming");
      this.texts.push(m.content);
    }
    for (const c of m.tool_calls || []) this.card(c.id, c.name).setArgs(c.arguments);
    if (m.usage) {
      this.outTokens += m.usage.output_tokens || 0;
      this.lastCtx = (m.usage.input_tokens || 0) + (m.usage.cache_read_tokens || 0) + (m.usage.cache_write_tokens || 0);
    }
    if (m.model) this.model = m.model;
    if (m.provider) this.provider = m.provider;
    if (m.stop_reason === "interrupted") this.notice("Interrupted", "warn");
    this.seg = null;
    this.beginStep();
    if (this.live && (m.tool_calls || []).length === 0) this.setStatus("Thinking");
  }

  notice(text, kind = "info", detail) {
    this.group = null;
    const n = h("div.notice", { class: `notice-${kind}` }, ico(kind === "error" ? "alert" : kind === "compact" ? "layers" : "zap", 14),
      h("span", { text }));
    if (detail) {
      const det = h("details.notice-detail", h("summary", { text: "Show summary" }));
      const body = h("div.md.small");
      renderMarkdown(body, detail);
      det.append(body);
      n.append(det);
    }
    this._insert(n);
    return n;
  }

  error(message) {
    const n = this.notice(message, "error");
    if (this.onRetry) n.append(h("button.btn.btn-sm", { text: "Retry", onclick: () => this.onRetry() }));
  }

  setStatus(label) {
    if (!this.live) return;
    if (!label) {
      if (this.statusEl) { this.statusEl.remove(); this.statusEl = null; clearInterval(this._timer); }
      return;
    }
    if (!this.statusEl) {
      this.statusEl = h("div.status", h("span.braille"),
        this.statusLabel = h("span.status-label"), this.statusTime = h("span.status-time"));
      this.body.append(this.statusEl);
      const tick = () => { this.statusTime.textContent = fmtDuration(Date.now() - this.started).replace(/\.\d/, ""); };
      tick();
      this._timer = setInterval(tick, 1000);
    }
    this.statusLabel.textContent = label;
  }

  finish({ stopReason, showFooter = true, isLast = false } = {}) {
    this.setStatus(null);
    this._closeReasoning();
    if (this.seg) this.seg.el.classList.remove("streaming");
    for (const c of Object.values(this.cards)) if (!c.result && stopReason) c.interrupted();
    this.live = false;
    this.el.classList.remove("live");
    if (stopReason === "interrupted") this.notice("Stopped", "warn");
    else if (stopReason === "max_steps") this.notice("Reached the step limit — send “continue” to keep going", "warn");
    else if (stopReason === "max_tokens") this.notice("Reply was cut off at the output limit", "warn");
    if (!showFooter) return;
    this.footer && this.footer.remove();
    const parts = [];
    if (this.durationMs) parts.push(`Worked for ${fmtDuration(this.durationMs)}`);
    const nTools = Object.keys(this.cards).length;
    if (nTools) parts.push(`${nTools} tool call${nTools > 1 ? "s" : ""}`);
    if (this.outTokens) parts.push(`${fmtTokens(this.outTokens)} tokens out`);
    if (this.model) parts.push(this.provider ? `${this.model} · via ${this.provider}` : this.model);
    const final = this.texts[this.texts.length - 1] || "";
    this.footer = h("div.turn-foot",
      h("span.turn-meta", parts.map((text) => h("span", { text }))),
      h("span.turn-actions",
        final ? h("button.mini-btn", { title: "Copy reply", html: icon("copy", 13), onclick: () => copyText(final) }) : null,
        isLast && this.onRetry ? h("button.mini-btn", { title: "Retry", html: icon("refresh", 13), onclick: () => this.onRetry() }) : null));
    this.body.append(this.footer);
  }
}

/** Render a full history. Returns the TurnView for the last turn (or null). */
/** A note ToolLoom wrote for the model after an undo or a rewind. */
export function noteView(content) {
  const text = (content || "").replace(/^\[ToolLoom: /, "").replace(/\]$/, "");
  return h("div.notice", { class: "notice-info" }, ico("rewind", 14), h("span", { text }));
}

export function renderHistory(thread, messages, { running, onRetry, onEdit, onRewind }) {
  const turns = [];
  let turn = null;
  const toolNames = {};
  for (const m of messages) {
    if (m.role === "user" && m.note) {
      thread.append(noteView(m.content));
    } else if (m.role === "user") {
      if ((m.content || "").startsWith(CONTINUE)) continue;
      if (turn) turns.push(turn);
      const rewind = m.turn && onRewind ? () => onRewind(m.id, m.content) : null;
      thread.append(userBubble(m.content || "", { onEdit, onRewind: rewind, images: m.images }));
      turn = new TurnView({ onRetry: () => onRetry(m.content) });
      turn.userText = m.content;
      thread.append(turn.el);
    } else if (m.role === "assistant") {
      if (!turn) { turn = new TurnView({}); thread.append(turn.el); }
      for (const c of m.tool_calls || []) toolNames[c.id] = c.name;
      turn.assistant(m);
    } else if (m.role === "tool" && turn) {
      turn.toolResult(m.tool_call_id, m.name || toolNames[m.tool_call_id], m.content, m.is_error, m.duration_ms, m.images);
    }
  }
  if (turn) turns.push(turn);
  turns.forEach((t, i) => {
    const last = i === turns.length - 1;
    if (last && running) {
      t.live = true;
      t.el.classList.add("live");
      t.setStatus("Working");
    } else {
      t.finish({ isLast: last });
    }
  });
  return turns[turns.length - 1] || null;
}
