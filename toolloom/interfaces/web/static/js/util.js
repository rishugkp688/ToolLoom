import { icon } from "./icons.js";

// Let append/replaceChildren take null/false/arrays (skipped / flattened) like h() does.
for (const proto of [Element.prototype, DocumentFragment.prototype]) {
  for (const name of ["append", "prepend", "replaceChildren"]) {
    const original = proto[name];
    proto[name] = function (...nodes) {
      return original.apply(this, nodes.flat(Infinity).filter((n) => n !== null && n !== undefined && n !== false));
    };
  }
}

/** h("div.a.b", {onclick, title, html, text, dataset}, ...children) */
export function h(sel, props, ...kids) {
  const [tag, ...classes] = sel.split(".");
  const node = document.createElement(tag || "div");
  if (classes.length) node.className = classes.join(" ");
  if (props && (typeof props !== "object" || props instanceof Node || Array.isArray(props))) {
    kids.unshift(props);
    props = null;
  }
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k === "class") node.className += (node.className ? " " : "") + v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k === "style" && typeof v === "object") Object.assign(node.style, v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, "");
    else node.setAttribute(k, v);
  }
  append(node, kids);
  return node;
}

function append(node, kids) {
  for (const kid of kids) {
    if (kid === null || kid === undefined || kid === false) continue;
    if (Array.isArray(kid)) append(node, kid);
    else node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
}

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
export const ico = (name, size, cls) => h("span.ico", { html: icon(name, size, cls) });
export const isMac = /Mac|iPhone|iPad/.test(navigator.platform);
export const modKey = isMac ? "⌘" : "Ctrl";

export function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export function fmtTokens(n) {
  if (!n) return "0";
  if (n < 1000) return String(n);
  if (n < 1_000_000) return (n / 1000).toFixed(n < 10_000 ? 1 : 0).replace(/\.0$/, "") + "k";
  return (n / 1_000_000).toFixed(1).replace(/\.0$/, "") + "M";
}

export function fmtDuration(ms) {
  if (ms === null || ms === undefined) return "";
  if (ms < 1000) return `${Math.max(ms, 1)}ms`;
  const s = ms / 1000;
  if (s < 60) return `${s < 10 ? s.toFixed(1) : Math.round(s)}s`;
  const m = Math.floor(s / 60);
  return `${m}m ${Math.round(s % 60)}s`;
}

export function relTime(ts) {
  const d = Date.now() / 1000 - ts;
  if (d < 60) return "now";
  if (d < 3600) return `${Math.floor(d / 60)}m`;
  if (d < 86400) return `${Math.floor(d / 3600)}h`;
  if (d < 7 * 86400) return `${Math.floor(d / 86400)}d`;
  return new Date(ts * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export function basename(p) {
  return String(p || "").replace(/[\\/]+$/, "").split(/[\\/]/).pop() || p;
}

export function dirname(p) {
  const parts = String(p || "").split("/");
  parts.pop();
  return parts.join("/");
}

export function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

export const prefs = {
  _data: (() => { try { return JSON.parse(localStorage.getItem("toolloom.prefs") || "{}"); } catch { return {}; } })(),
  get(key, fallback) { return key in this._data ? this._data[key] : fallback; },
  set(key, value) { this._data[key] = value; localStorage.setItem("toolloom.prefs", JSON.stringify(this._data)); },
};

// ------------------------------------------------------------------ toasts

export function toast(message, kind = "info", ms = 3200) {
  const icons = { info: "check", error: "alert", warn: "alert" };
  const t = h("div.toast", { class: `toast-${kind}` }, ico(icons[kind] || "check", 15), h("span", { text: message }));
  document.getElementById("toasts").append(t);
  requestAnimationFrame(() => t.classList.add("show"));
  setTimeout(() => { t.classList.remove("show"); setTimeout(() => t.remove(), 250); }, ms);
}

export async function copyText(text, label = "Copied to clipboard") {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = h("textarea", { style: { position: "fixed", opacity: 0 } });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  toast(label);
}

export function download(filename, text, type = "text/markdown") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = h("a", { href: url, download: filename });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ------------------------------------------------------------------ modal / dialogs

export function modal({ title, body, actions = [], wide = false, onClose }) {
  const dlg = h("dialog.modal", { class: wide ? "modal-wide" : "" });
  const close = (value) => { dlg.close(); dlg.remove(); onClose && onClose(value); };
  dlg.append(
    h("div.modal-head", h("h2", { text: title }),
      h("button.icon-btn", { title: "Close", html: icon("x", 16), onclick: () => close(null) })),
    h("div.modal-body", body),
    actions.length ? h("div.modal-actions", actions.map((a) =>
      h("button.btn", { class: a.kind ? `btn-${a.kind}` : "", text: a.label, onclick: () => (a.run ? a.run(close) : close(a.value)) }))) : null,
  );
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(null); });
  dlg.addEventListener("mousedown", (e) => { if (e.target === dlg) close(null); });
  document.body.append(dlg);
  dlg.showModal();
  return { dlg, close };
}

export function confirmDialog({ title, message, confirm = "Confirm", danger = false }) {
  return new Promise((resolve) => {
    modal({
      title, body: h("p.muted", { text: message }), onClose: (v) => resolve(!!v),
      actions: [{ label: "Cancel", value: false }, { label: confirm, kind: danger ? "danger" : "primary", value: true }],
    });
  });
}

// ------------------------------------------------------------------ popover menu

/** Where a floating element must live to appear above `anchor`. An open modal <dialog>
 *  sits in the browser's top layer, above every z-index, so a popover opened from inside
 *  one has to be mounted inside that dialog or it shows up behind it. */
export function floatingHost(anchor) {
  return (anchor && anchor.closest("dialog[open]")) || document.body;
}

/** Position a fixed element next to `anchor`: below it when there's room, else above. */
export function placeNear(el, anchor, { align = "left", gap = 6, prefer = "below" } = {}) {
  const r = anchor.getBoundingClientRect();
  const w = el.offsetWidth, hgt = el.offsetHeight;
  const below = innerHeight - r.bottom - gap - 8, above = r.top - gap - 8;
  const down = prefer === "below" ? below >= hgt || below >= above : !(above >= hgt || above >= below);
  const left = align === "right" ? r.right - w : r.left;
  el.style.left = `${Math.max(8, Math.min(left, innerWidth - w - 8))}px`;
  el.style.top = el.style.bottom = "";
  if (down) {
    el.style.top = `${r.bottom + gap}px`;
    el.style.setProperty("--space", `${Math.max(160, below)}px`);
  } else {
    el.style.bottom = `${innerHeight - r.top + gap}px`;
    el.style.setProperty("--space", `${Math.max(160, above)}px`);
  }
}

let openMenu = null;
let openMenuAnchor = null;
export function closeMenu() { if (openMenu) { openMenu.remove(); openMenu = null; openMenuAnchor = null; } }

export function menu(anchor, items, { align = "right" } = {}) {
  // Clicking the same control again closes its menu instead of reopening it.
  if (openMenu && openMenuAnchor === anchor) { closeMenu(); return null; }
  closeMenu();
  const m = h("div.menu", items.map((it) => it === "-" ? h("div.menu-sep")
    : h("button.menu-item", { class: it.danger ? "danger" : "", onclick: (e) => { e.stopPropagation(); closeMenu(); it.run(); } },
      it.icon ? ico(it.icon, 15) : null, h("span", { text: it.label }),
      it.desc ? h("span.menu-desc", { text: it.desc }) : null,
      it.hint ? h("kbd", { text: it.hint }) : null,
      it.checked !== undefined ? h("span.menu-check", it.checked ? ico("check", 14) : null) : null)));
  floatingHost(anchor).append(m);
  placeNear(m, anchor, { align });
  openMenu = m;
  openMenuAnchor = anchor;
  return m;
}
document.addEventListener("mousedown", (e) => {
  if (openMenu && !openMenu.contains(e.target) && !openMenuAnchor?.contains(e.target)) closeMenu();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && openMenu) {
    closeMenu();
    e.preventDefault(); // inside Settings, Escape should close the menu, not the dialog
  }
}, true);

/** Fuzzy score: lower is better; -1 = no match. */
export function fuzzy(query, text) {
  const q = query.toLowerCase(), t = text.toLowerCase();
  if (!q) return 0;
  const i = t.indexOf(q);
  if (i >= 0) return i === 0 ? 0 : 1 + i / 100;
  let pos = -1, gaps = 0;
  for (const ch of q) {
    const n = t.indexOf(ch, pos + 1);
    if (n < 0) return -1;
    gaps += n - pos - 1;
    pos = n;
  }
  return 5 + gaps / 10;
}

export function langOf(path) {
  const ext = String(path || "").split(".").pop().toLowerCase();
  const map = {
    py: "python", js: "javascript", mjs: "javascript", cjs: "javascript", jsx: "javascript", ts: "typescript",
    tsx: "typescript", json: "json", sh: "bash", bash: "bash", zsh: "bash", html: "html", htm: "html", xml: "html",
    svg: "html", vue: "html", css: "css", scss: "css", go: "go", rs: "rust", java: "java", kt: "java", c: "c",
    h: "c", cpp: "c", cc: "c", hpp: "c", cs: "c", sql: "sql", yml: "yaml", yaml: "yaml", toml: "toml", ini: "toml",
    md: "markdown", rb: "ruby", php: "php", swift: "swift", diff: "diff", patch: "diff", lua: "lua",
  };
  return map[ext] || "";
}

/** Thumbnails for images: {media_type, data} from the transcript, or {url}. */
export function imageStrip(images) {
  if (!images || !images.length) return null;
  return h("div.img-strip", images.map((i) => {
    const src = i.url || `data:${i.media_type};base64,${i.data}`;
    return h("button.img-thumb", { title: "Enlarge", "aria-expanded": "false",
      onclick: (e) => {
        const big = e.currentTarget.classList.toggle("big");
        e.currentTarget.setAttribute("aria-expanded", String(big));
        e.currentTarget.title = big ? "Shrink" : "Enlarge";
      } },
      h("img", { src, alt: "Image", loading: "lazy" }));
  }));
}
