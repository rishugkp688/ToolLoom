// The composer: autosizing input, slash commands, @file mentions, attachments, send/stop/steer.
import { h, ico, $, debounce, prefs, toast, modKey } from "./util.js";
import { icon } from "./icons.js";
import { get, post, q, fileToBase64 } from "./api.js";

export class Composer {
  constructor({ onSend, onStop, commands, getSessionId, ensureSession }) {
    this.onSend = onSend;
    this.onStop = onStop;
    this.commands = commands;
    this.getSessionId = getSessionId;
    this.ensureSession = ensureSession;
    this.running = false;
    this.attachments = [];
    this.suggest = { open: false, items: [], active: 0, kind: null };
    this.input = $("#input");
    this.sendBtn = $("#send");
    this.box = $("#suggest");
    this.attachBox = $("#attachments");
    this.hint = $("#composer-hint");
    $("#attach").innerHTML = icon("paperclip", 17);
    $("#attach").onclick = () => $("#file-input").click();
    $("#file-input").onchange = (e) => { this.addFiles([...e.target.files]); e.target.value = ""; };
    this.input.addEventListener("input", () => { this.autosize(); this.updateSuggest(); this.paint(); });
    this.input.addEventListener("keydown", (e) => this.keydown(e));
    this.input.addEventListener("paste", (e) => {
      const files = [...(e.clipboardData?.files || [])];
      if (files.length) { e.preventDefault(); this.addFiles(files); }
    });
    this.input.addEventListener("blur", () => setTimeout(() => this.closeSuggest(), 150));
    this.sendBtn.onclick = () => this.primary();
    this.setupDrop();
    this.paint();
  }

  get value() { return this.input.value; }
  set value(v) { this.input.value = v; this.autosize(); this.paint(); }
  focus() { this.input.focus(); }

  autosize() {
    this.input.style.height = "auto";
    this.input.style.height = Math.min(this.input.scrollHeight, Math.round(innerHeight * 0.4)) + "px";
  }

  setRunning(on, external = false) { this.running = on; this.external = external; this.paint(); }

  paint() {
    const hasText = this.input.value.trim().length > 0 || this.attachments.some((a) => a.path);
    const external = this.running && this.external;  // read-only: another process runs it
    const stop = this.running && !external && !hasText;
    this.sendBtn.innerHTML = icon(stop ? "stop" : "arrowUp", 17);
    this.sendBtn.classList.toggle("is-stop", stop);
    this.sendBtn.disabled = external || (!stop && !hasText);
    this.sendBtn.title = external ? "Running in another ToolLoom process"
      : stop ? "Stop (Esc)" : this.running ? "Steer: delivered at the agent's next step" : "Send";
    const key = prefs.get("sendKey", "enter") === "enter" ? "Enter" : `${modKey}+Enter`;
    this.hint.textContent = external ? "Running in another ToolLoom process · read-only until it finishes"
      : this.running ? (hasText ? `${key} to steer` : "Esc to stop") : "";
  }

  primary() {
    if (this.running && !this.input.value.trim() && !this.attachments.length) return this.onStop();
    this.submit();
  }

  submit() {
    let text = this.input.value.trim();
    if (this.attachments.some((a) => a.uploading)) return toast("Wait for uploads to finish", "warn");
    const files = this.attachments.filter((a) => a.path).map((a) => a.path);
    if (!text && !files.length) return;
    if (text.startsWith("/") && !text.includes("\n")) {
      const [name, ...rest] = text.split(" ");
      const cmd = this.commands().find((c) => c.name === name);
      if (cmd) { this.value = ""; this.closeSuggest(); cmd.run(rest.join(" ").trim()); return; }
    }
    if (this.running && this.external) return toast("This session is running in another ToolLoom process; wait for it to finish", "warn");
    if (files.length) text += `${text ? "\n\n" : ""}[Attached files: ${files.join(", ")}]`;
    const images = files.filter((f) => /\.(png|jpe?g|gif|webp)$/i.test(f));
    this.value = "";
    this.attachments = [];
    this.renderAttachments();
    this.closeSuggest();
    this.onSend(text, images);
  }

  keydown(e) {
    if (this.suggest.open) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const n = this.suggest.items.length;
        this.suggest.active = (this.suggest.active + (e.key === "ArrowDown" ? 1 : -1) + n) % n;
        this.renderSuggest();
        return;
      }
      if (e.key === "Enter" || e.key === "Tab") {
        if (this.suggest.items.length) { e.preventDefault(); this.pick(this.suggest.items[this.suggest.active]); return; }
      }
      if (e.key === "Escape") { e.preventDefault(); this.closeSuggest(); return; }
    }
    if (e.key === "Escape" && this.running && !this.input.value) { e.preventDefault(); this.onStop(); return; }
    if (e.key === "ArrowUp" && !this.input.value && this.lastSent) { e.preventDefault(); this.value = this.lastSent; return; }
    if (e.key === "Enter" && !e.isComposing) {
      const mode = prefs.get("sendKey", "enter");
      const mod = e.metaKey || e.ctrlKey;
      if ((mode === "enter" && !e.shiftKey && !mod) || (mode === "mod" && mod) || (mode === "enter" && mod)) {
        e.preventDefault();
        this.submit();
      }
    }
  }

  // ---------------------------------------------------------- suggestions

  tokenBeforeCaret() {
    const pos = this.input.selectionStart;
    const before = this.input.value.slice(0, pos);
    const m = before.match(/(^|\s)@([\w./\\-]*)$/);
    if (m) return { kind: "mention", query: m[2], start: pos - m[2].length - 1, end: pos };
    const s = before.match(/^\/(\S*)$/);
    if (s && !this.input.value.slice(pos).includes("\n")) return { kind: "slash", query: s[1], start: 0, end: pos };
    return null;
  }

  updateSuggest() {
    const tok = this.tokenBeforeCaret();
    if (!tok) return this.closeSuggest();
    this.suggest.token = tok;
    if (tok.kind === "slash") {
      const items = this.commands().filter((c) => c.name.slice(1).startsWith(tok.query.toLowerCase()));
      this.showSuggest("slash", items.map((c) => ({ label: c.name, desc: c.desc, icon: c.icon, value: c })));
    } else {
      this.searchFiles(tok.query);
    }
  }

  searchFiles = debounce(async (query) => {
    const sid = this.getSessionId();
    if (!sid) { this.showSuggest("mention", [], "Send a first message to enable file mentions"); return; }
    try {
      const files = await get(`/api/sessions/${sid}/search?${q({ q: query })}`);
      const tok = this.tokenBeforeCaret();
      if (!tok || tok.kind !== "mention") return;
      this.showSuggest("mention", files.slice(0, 12).map((f) => {
        const parts = f.split("/");
        return { label: parts.pop(), desc: parts.join("/"), icon: "file", value: f };
      }), files.length ? null : "No matching files");
    } catch { this.closeSuggest(); }
  }, 100);

  showSuggest(kind, items, empty) {
    this.suggest = { ...this.suggest, open: true, kind, items, active: 0, empty };
    this.renderSuggest();
  }

  renderSuggest() {
    const { items, active, kind, empty } = this.suggest;
    this.box.hidden = false;
    this.box.replaceChildren(
      h("div.suggest-head", { text: kind === "slash" ? "Commands" : "Files" }),
      ...items.map((it, i) => h("button.suggest-item", {
        class: i === active ? "active" : "",
        onmousedown: (e) => { e.preventDefault(); this.pick(it); },
      }, ico(it.icon || "file", 14), h("span.si-label", { text: it.label }), h("span.si-desc", { text: it.desc || "" }))),
      !items.length ? h("div.suggest-empty", { text: empty || "Nothing found" }) : null);
    const el = this.box.querySelectorAll(".suggest-item")[active];
    el && el.scrollIntoView({ block: "nearest" });
  }

  closeSuggest() { this.suggest.open = false; this.box.hidden = true; }

  pick(item) {
    const tok = this.suggest.token;
    if (this.suggest.kind === "slash") {
      this.value = "";
      this.closeSuggest();
      item.value.run("");
      return;
    }
    const v = this.input.value;
    const insert = `@${item.value} `;
    this.input.value = v.slice(0, tok.start) + insert + v.slice(tok.end);
    const caret = tok.start + insert.length;
    this.input.setSelectionRange(caret, caret);
    this.closeSuggest();
    this.autosize();
    this.paint();
    this.input.focus();
  }

  insertMention(path) {
    const v = this.input.value;
    this.value = v + (v && !v.endsWith(" ") ? " " : "") + `@${path} `;
    this.focus();
  }

  // ---------------------------------------------------------- attachments

  async addFiles(files) {
    if (!files.length) return;
    const sid = await this.ensureSession();
    for (const file of files) {
      const a = { name: file.name, size: file.size, uploading: true };
      this.attachments.push(a);
      this.renderAttachments();
      try {
        const res = await post(`/api/sessions/${sid}/upload`, { name: file.name, data: await fileToBase64(file) });
        a.path = res.path;
      } catch (err) {
        toast(`Upload failed: ${err.message}`, "error");
        this.attachments = this.attachments.filter((x) => x !== a);
      }
      a.uploading = false;
      this.renderAttachments();
    }
    this.paint();
  }

  renderAttachments() {
    this.attachBox.hidden = !this.attachments.length;
    this.attachBox.replaceChildren(...this.attachments.map((a) => h("span.attach-chip", { class: a.uploading ? "uploading" : "" },
      ico(a.uploading ? "refresh" : "paperclip", 13, a.uploading ? "spin" : ""),
      h("span", { text: a.name }),
      h("button", { title: "Remove", html: icon("x", 12), onclick: () => { this.attachments = this.attachments.filter((x) => x !== a); this.renderAttachments(); this.paint(); } }))));
  }

  setupDrop() {
    const drop = $("#drop");
    let depth = 0;
    window.addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { depth++; drop.hidden = false; } });
    window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) drop.hidden = true; });
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => {
      e.preventDefault();
      depth = 0;
      drop.hidden = true;
      this.addFiles([...(e.dataTransfer?.files || [])]);
    });
  }
}
