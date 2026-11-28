// Command palette (Ctrl/Cmd+K): actions + sessions, fuzzy-filtered.
import { h, ico, fuzzy, relTime, basename } from "./util.js";

let open = null;

export function openPalette(app) {
  if (open) { open.close(); return; }
  const input = h("input.pal-input", { placeholder: "Type a command or search sessions…", spellcheck: "false" });
  const list = h("div.pal-list");
  const dlg = h("dialog.palette", h("div.pal-head", ico("search", 16), input), list);
  let active = 0, items = [];
  const close = () => { dlg.close(); dlg.remove(); open = null; };
  open = { close };

  const actions = app.paletteActions();
  const render = () => {
    const qv = input.value.trim();
    const acts = actions.map((a) => ({ ...a, score: fuzzy(qv, a.label + " " + (a.keywords || "")) })).filter((a) => a.score >= 0);
    const sess = app.sessions.map((s) => ({
      label: s.title || "Untitled session", icon: s.running ? "zap" : "clock", hint: `${basename(s.workspace)} · ${relTime(s.updated)}`,
      run: () => app.openSession(s.id), score: fuzzy(qv, (s.title || "") + " " + s.workspace),
    })).filter((s) => s.score >= 0);
    if (qv) { acts.sort((a, b) => a.score - b.score); sess.sort((a, b) => a.score - b.score); }
    items = [];
    list.innerHTML = "";
    const group = (label, arr) => {
      if (!arr.length) return;
      list.append(h("div.pal-group", { text: label }));
      for (const it of arr) {
        const idx = items.length;
        items.push(it);
        list.append(h("button.pal-item", {
          class: idx === active ? "active" : "",
          onclick: () => { close(); it.run(); },
          onmousemove: () => { if (active !== idx) { active = idx; paint(); } },
        }, ico(it.icon || "zap", 15), h("span.pal-label", { text: it.label }), it.hint ? h("span.pal-hint", { text: it.hint }) : null));
      }
    };
    group("Actions", acts.slice(0, qv ? 8 : 12));
    group("Sessions", sess.slice(0, 12));
    if (!items.length) list.append(h("div.pal-empty", { text: "No results" }));
  };
  const paint = () => {
    list.querySelectorAll(".pal-item").forEach((el, i) => el.classList.toggle("active", i === active));
    list.querySelectorAll(".pal-item")[active]?.scrollIntoView({ block: "nearest" });
  };
  input.addEventListener("input", () => { active = 0; render(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { active = Math.min(active + 1, items.length - 1); paint(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); paint(); e.preventDefault(); }
    else if (e.key === "Enter") { const it = items[active]; if (it) { close(); it.run(); } e.preventDefault(); }
  });
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  dlg.addEventListener("mousedown", (e) => { if (e.target === dlg) close(); });
  document.body.append(dlg);
  dlg.showModal();
  render();
  input.focus();
}
