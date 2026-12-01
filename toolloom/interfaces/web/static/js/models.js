// Searchable, grouped model picker popover, with a tab per backend (Command Code,
// Bedrock, Ollama...): the same model can be served by more than one, so the backend
// is always shown.
import { h, ico, fuzzy, fmtTokens, prefs, floatingHost, placeNear, toast } from "./util.js";

const VENDORS = {
  claude: "Anthropic", anthropic: "Anthropic", gpt: "OpenAI", o1: "OpenAI", o3: "OpenAI", o4: "OpenAI",
  openai: "OpenAI", gemini: "Google", google: "Google", gemma: "Google", deepseek: "DeepSeek", qwen: "Qwen",
  llama: "Meta", "meta-llama": "Meta", meta: "Meta", mistral: "Mistral", mistralai: "Mistral", codestral: "Mistral",
  grok: "xAI", "x-ai": "xAI", xai: "xAI", kimi: "Moonshot", moonshotai: "Moonshot", moonshot: "Moonshot",
  glm: "Zhipu", "z-ai": "Zhipu", zai: "Zhipu", minimax: "MiniMax", nvidia: "NVIDIA", cohere: "Cohere",
  microsoft: "Microsoft", phi: "Microsoft", amazon: "Amazon", nova: "Amazon", writer: "Writer", twelvelabs: "TwelveLabs",
};
// Bedrock's cross-region inference profiles start with a geography: us.anthropic.claude-...
const REGION_PREFIXES = new Set(["us", "eu", "apac", "global", "us-gov", "jp", "au", "ca"]);

// Configured backends, from /api/config: [{name, type, default}].
let backends = [];
export function setBackends(list) { backends = Array.isArray(list) ? list : []; }
export function getBackends() { return backends; }
const defaultBackend = () => (backends.find((b) => b.default) || {}).name || "";
const isBedrock = (name) => (backends.find((b) => b.name === name) || {}).type === "bedrock" || name === "bedrock";

// "bedrock:us.anthropic.x" -> ["bedrock", "us.anthropic.x"]; a bare id is the default backend's.
export function splitRef(ref) {
  if (!ref) return [defaultBackend(), ""];
  const i = ref.indexOf(":");
  if (i > 0 && backends.some((b) => b.name === ref.slice(0, i))) return [ref.slice(0, i), ref.slice(i + 1)];
  return [defaultBackend(), ref];
}
export function backendOf(ref) { return splitRef(ref)[0]; }
// "backend:model" (what /api/models returns), so ids compare equal however they were written.
export function qualify(ref) {
  if (!ref) return ref;
  const [backend, id] = splitRef(ref);
  return backend ? `${backend}:${id}` : ref;
}
export const sameModel = (a, b) => !!a && !!b && qualify(a) === qualify(b);

// Stored bare ids meant "on the default backend": pin them to the current one, once,
// so they keep their meaning if the default backend changes later.
export function migrateModelPrefs() {
  if (!backends.length || prefs.get("modelsQualified", false)) return;
  const dm = prefs.get("defaultModel", null);
  if (dm) prefs.set("defaultModel", qualify(dm));
  prefs.set("recentModels", [...new Set(prefs.get("recentModels", []).map(qualify))]);
  prefs.set("modelsQualified", true);
}

export function backendLabel(name) {
  const b = backends.find((x) => x.name === name);
  if (!name) return "";
  if (b && b.type === "bedrock") return name === "bedrock" ? "Amazon Bedrock" : `${name} (Bedrock)`;
  if (name === "commandcode") return "Command Code";
  return name.charAt(0).toUpperCase() + name.slice(1);
}

function bedrockParts(id) {
  const parts = id.split(".");
  if (parts.length > 2 && REGION_PREFIXES.has(parts[0])) parts.shift();
  return parts; // [vendor, model...]
}

export function vendorOf(model) {
  const [backend, id] = splitRef(model.id);
  const name = model.provider || backend;
  if (isBedrock(name)) {
    const vendor = bedrockParts(id.toLowerCase())[0];
    return VENDORS[vendor] || vendor.charAt(0).toUpperCase() + vendor.slice(1);
  }
  const b = backends.find((x) => x.name === name);
  if (b && b.type === "openai" && name !== "commandcode") return `${backendLabel(name)} (local)`;
  const lower = id.toLowerCase();
  const head = lower.includes("/") ? lower.split("/")[0] : lower.split(/[-:.]/)[0];
  return VENDORS[head] || head.charAt(0).toUpperCase() + head.slice(1);
}

export function shortName(ref) {
  if (!ref) return "Select model";
  const [backend, id] = splitRef(ref);
  let tail = id, region = "";
  if (isBedrock(backend)) {
    const head = id.split(".")[0];
    if (REGION_PREFIXES.has(head)) region = ` (${head})`;  // us./global. profiles vs on-demand ids
    tail = bedrockParts(id).slice(1).join(".") || id;  // claude-opus-5-5
  } else if (!id.includes(":") || id.includes("/")) tail = id.split("/").pop();
  return tail.replace(/-\d{8}(-v\d+(:\d+)?)?$/, "").replace(/-v\d+(:\d+)?$/, "").replace(/-\d+:\d+$/, "") + region;
}

export function rememberModel(id) {
  id = qualify(id);
  const recent = prefs.get("recentModels", []).filter((m) => m !== id);
  recent.unshift(id);
  prefs.set("recentModels", recent.slice(0, 5));
}

let current = null;
let currentAnchor = null;
export function closeModelPicker() { if (current) { current.remove(); current = null; currentAnchor = null; } }

// What the picker shows: the backend's own label (e.g. a Bedrock inference profile's
// name) when it has one, else a short form of the id.
const displayName = (m) => (m.label && m.label !== m.id ? m.label : shortName(m.id));
// Same, for a model reference that may or may not be in the loaded catalogue.
export function modelName(ref, models = []) {
  const m = models.find((x) => sameModel(x.id, ref));
  return m ? displayName(m) : shortName(ref);
}

// `refresh`, when given, re-fetches the catalogue from every backend and resolves to it.
export function openModelPicker(anchor, models, selected, onSelect, refresh) {
  // Clicking the same control again closes the picker instead of reopening it.
  if (current && currentAnchor === anchor) { closeModelPicker(); return; }
  closeModelPicker();
  selected = qualify(selected);
  let query = "", active = 0, flat = [];
  let names = [...new Set([...backends.map((b) => b.name), ...models.map((m) => m.provider)].filter(Boolean))];
  let backend = prefs.get("pickerBackend", "all");
  if (backend !== "all" && !names.includes(backend)) backend = "all";
  const input = h("input.mp-search", { placeholder: "Search models…", spellcheck: "false" });
  const tabs = h("div.mp-tabs");
  const list = h("div.mp-list");
  const count = h("span");
  const reload = refresh ? h("button.mp-refresh", { title: "Re-fetch the model list from every backend", onclick: async () => {
    reload.disabled = true;
    reload.textContent = "Refreshing…";
    try {
      models = await refresh();
      if (!current) return;  // closed meanwhile
      renderTabs(); render(); input.focus();
      toast(`Model list refreshed · ${models.length} models`);
    } catch (err) { toast(err.message, "error"); }
    reload.disabled = false;
    reload.textContent = "Refresh";
  } }, "Refresh") : null;
  const pop = h("div.popover.model-picker", h("div.mp-head", ico("search", 14), input), tabs, list,
    h("div.mp-foot", count, h("span", { text: "↑↓ to navigate · Enter to select" }), reload));

  const choose = (id) => { rememberModel(id); closeModelPicker(); onSelect(id); };

  const renderTabs = () => {
    names = [...new Set([...backends.map((b) => b.name), ...models.map((m) => m.provider)].filter(Boolean))];
    tabs.innerHTML = "";
    tabs.hidden = names.length < 2;
    for (const name of ["all", ...names]) {
      const n = name === "all" ? models.length : models.filter((m) => m.provider === name).length;
      tabs.append(h("button.mp-tab", {
        class: name === backend ? "on" : "",
        title: name === "all" ? "Models from every backend" : `Models served by ${backendLabel(name)}`,
        onclick: () => { backend = name; prefs.set("pickerBackend", name); active = 0; renderTabs(); render(); input.focus(); },
      }, h("span", { text: name === "all" ? "All" : backendLabel(name) }), h("span.mp-tab-n", { text: String(n) })));
    }
  };

  const render = () => {
    list.innerHTML = "";
    flat = [];
    const pool = backend === "all" ? models : models.filter((m) => m.provider === backend);
    count.textContent = `${pool.length} models${backend === "all" ? "" : ` on ${backendLabel(backend)}`}`;
    const recent = prefs.get("recentModels", []);
    let items = pool.map((m) => {
      const a = fuzzy(query, m.id), b = m.label ? fuzzy(query, m.label) : -1;
      return { m, score: a < 0 ? b : b < 0 ? a : Math.min(a, b) };
    }).filter((x) => x.score >= 0);
    if (query) items.sort((a, b) => a.score - b.score);
    const groups = new Map();
    if (!query) {
      const rec = recent.map((id) => models.find((m) => sameModel(m.id, id)) || { id: qualify(id), provider: backendOf(id) })
        .filter((m) => backend === "all" || m.provider === backend);
      if (rec.length) groups.set("Recent", rec);
    }
    const many = backend === "all" && names.length > 1;
    for (const { m } of items) {
      const g = query ? "Results" : many ? `${backendLabel(m.provider)} · ${vendorOf(m)}` : vendorOf(m);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push(m);
    }
    if (query && !items.some((x) => sameModel(x.m.id, query))) {
      const custom = qualify(backend === "all" || backend === defaultBackend() || query.startsWith(backend + ":")
        ? query : `${backend}:${query}`);
      groups.set("Custom", [{ id: custom, provider: backendOf(custom), custom: true }]);
    }
    for (const [label, ms] of groups) {
      list.append(h("div.mp-group", { text: label }));
      for (const m of ms) {
        const idx = flat.length;
        flat.push(m.id);
        list.append(h("button.mp-item", {
          class: (m.id === selected ? "selected " : "") + (idx === active ? "active" : ""),
          title: m.label && m.label !== m.id ? `${m.label}\n${m.id}` : m.id,
          onclick: () => choose(m.id),
          onmousemove: () => { if (active !== idx) { active = idx; highlight(); } },
        }, h("span.mp-name", { text: m.custom ? `Use “${m.id}”` : displayName(m) }),
          h("span.mp-backend", { text: m.provider || backendOf(m.id) }),
          m.context_window ? h("span.mp-ctx", { text: fmtTokens(m.context_window) }) : h("span"),
          m.id === selected ? ico("check", 14) : h("span")));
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
  currentAnchor = anchor;
  renderTabs();
  render(); // fill the list first, so placement measures the picker's real height
  // The composer's picker opens upward (the composer is at the bottom of the page);
  // elsewhere, such as Settings, it opens wherever there is more room.
  placeNear(pop, anchor, { gap: 8, prefer: anchor.closest(".composer") ? "above" : "below" });
  input.focus();
  setTimeout(() => document.addEventListener("mousedown", function off(e) {
    // Not when the click is on the anchor: its own click handler toggles the picker.
    if (current && !current.contains(e.target) && !anchor.contains(e.target)) closeModelPicker();
    if (!current) document.removeEventListener("mousedown", off);
  }), 0);
}
