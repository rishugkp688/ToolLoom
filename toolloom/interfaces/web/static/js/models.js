// Searchable, grouped model picker popover.
import { h, ico, fuzzy, fmtTokens, prefs, floatingHost, placeNear } from "./util.js";

const VENDORS = {
  claude: "Anthropic", anthropic: "Anthropic", gpt: "OpenAI", o1: "OpenAI", o3: "OpenAI", o4: "OpenAI",
  openai: "OpenAI", gemini: "Google", google: "Google", gemma: "Google", deepseek: "DeepSeek", qwen: "Qwen",
  llama: "Meta", "meta-llama": "Meta", mistral: "Mistral", mistralai: "Mistral", codestral: "Mistral",
  grok: "xAI", "x-ai": "xAI", kimi: "Moonshot", moonshotai: "Moonshot", glm: "Zhipu", "z-ai": "Zhipu",
  minimax: "MiniMax", nvidia: "NVIDIA", cohere: "Cohere", microsoft: "Microsoft", phi: "Microsoft",
};

export function vendorOf(model) {
  if (model.provider && model.provider !== "commandcode" && model.id.startsWith(model.provider + ":")) {
    return model.provider.charAt(0).toUpperCase() + model.provider.slice(1) + " (local)";
  }
  const id = model.id.toLowerCase();
  const head = id.includes("/") ? id.split("/")[0] : id.split(/[-:.]/)[0];
  return VENDORS[head] || head.charAt(0).toUpperCase() + head.slice(1);
}

export function shortName(id) {
  if (!id) return "Select model";
  const tail = id.includes(":") && !id.includes("/") ? id : id.split("/").pop();
  return tail.replace(/-\d{8}$/, "");
}

export function rememberModel(id) {
  const recent = prefs.get("recentModels", []).filter((m) => m !== id);
  recent.unshift(id);
  prefs.set("recentModels", recent.slice(0, 5));
}

let current = null;
export function closeModelPicker() { if (current) { current.remove(); current = null; } }

export function openModelPicker(anchor, models, selected, onSelect) {
  closeModelPicker();
  let query = "", active = 0, flat = [];
  const input = h("input.mp-search", { placeholder: "Search models…", spellcheck: "false" });
  const list = h("div.mp-list");
  const pop = h("div.popover.model-picker", h("div.mp-head", ico("search", 14), input), list,
    h("div.mp-foot", h("span", { text: `${models.length} models` }), h("span", { text: "↑↓ to navigate · Enter to select" })));

  const choose = (id) => { rememberModel(id); closeModelPicker(); onSelect(id); };

  const render = () => {
    list.innerHTML = "";
    flat = [];
    const recent = prefs.get("recentModels", []);
    let items = models.map((m) => ({ m, score: fuzzy(query, m.id) })).filter((x) => x.score >= 0);
    if (query) items.sort((a, b) => a.score - b.score);
    const groups = new Map();
    if (!query) {
      const rec = recent.map((id) => models.find((m) => m.id === id) || { id, provider: "" }).filter(Boolean);
      if (rec.length) groups.set("Recent", rec);
    }
    for (const { m } of items) {
      const g = query ? "Results" : vendorOf(m);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(m);
    }
    if (query && !items.some((x) => x.m.id === query)) {
      groups.set("Custom", [{ id: query, provider: "", custom: true }]);
    }
    for (const [label, ms] of groups) {
      list.append(h("div.mp-group", { text: label }));
      for (const m of ms) {
        const idx = flat.length;
        flat.push(m.id);
        list.append(h("button.mp-item", {
          class: (m.id === selected ? "selected " : "") + (idx === active ? "active" : ""),
          onclick: () => choose(m.id),
          onmousemove: () => { if (active !== idx) { active = idx; highlight(); } },
        }, h("span.mp-name", { text: m.custom ? `Use “${m.id}”` : shortName(m.id) }),
          h("span.mp-id", { text: m.custom ? "custom model id" : m.id }),
          m.context_window ? h("span.mp-ctx", { text: fmtTokens(m.context_window) }) : null,
          m.id === selected ? ico("check", 14) : null));
      }
    }
    if (!flat.length) list.append(h("div.mp-empty", { text: "No models match" }));
  };
  const highlight = () => {
    list.querySelectorAll(".mp-item").forEach((el, i) => el.classList.toggle("active", i === active));
    const el = list.querySelectorAll(".mp-item")[active];
    el && el.scrollIntoView({ block: "nearest" });
  };

  input.addEventListener("input", () => { query = input.value.trim(); active = 0; render(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "ArrowDown") { active = Math.min(active + 1, flat.length - 1); highlight(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { active = Math.max(active - 1, 0); highlight(); e.preventDefault(); }
    else if (e.key === "Enter") { if (flat[active]) choose(flat[active]); e.preventDefault(); }
    else if (e.key === "Escape") {
      closeModelPicker();
      e.preventDefault(); // inside Settings, close the picker but keep the dialog open
      e.stopPropagation();
    }
  });

  floatingHost(anchor).append(pop);
  current = pop;
  render(); // fill the list first, so placement measures the picker's real height
  // The composer's picker opens upward (the composer is at the bottom of the page);
  // elsewhere, such as Settings, it opens wherever there is more room.
  placeNear(pop, anchor, { gap: 8, prefer: anchor.closest(".composer") ? "above" : "below" });
  input.focus();
  setTimeout(() => document.addEventListener("mousedown", function off(e) {
    if (current && !current.contains(e.target) && !anchor.contains(e.target)) { closeModelPicker(); }
    if (!current) document.removeEventListener("mousedown", off);
  }), 0);
}
