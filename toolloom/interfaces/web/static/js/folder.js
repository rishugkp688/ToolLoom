// Workspace folder picker.
import { h, ico, modal, basename, prefs } from "./util.js";
import { icon } from "./icons.js";
import { get, q } from "./api.js";

export function rememberWorkspace(path) {
  const list = prefs.get("recentWorkspaces", []).filter((p) => p !== path);
  list.unshift(path);
  prefs.set("recentWorkspaces", list.slice(0, 8));
}

export function pickFolder(initial, recentFromSessions = []) {
  return new Promise((resolve) => {
    let current = initial;
    const pathInput = h("input.input.mono.fp-path", { spellcheck: "false" });
    const list = h("div.fp-list");
    const recent = [...new Set([...prefs.get("recentWorkspaces", []), ...recentFromSessions])].slice(0, 8);
    const go = async (path) => {
      list.replaceChildren(h("div.p-loading", { text: "Loading…" }));
      try {
        const res = await get(`/api/fs/dirs?${q({ path: path || "" })}`);
        current = res.path;
        pathInput.value = res.path;
        list.replaceChildren(
          res.parent ? h("button.fp-row", { onclick: () => go(res.parent) }, ico("arrowLeft", 14), h("span", { text: ".." })) : null,
          ...res.dirs.map((d) => h("button.fp-row", { onclick: () => go(d.path), ondblclick: () => done(d.path) },
            ico("folder", 15, "dir-ico"), h("span", { text: d.name }), d.git ? h("span.badge", { html: icon("gitBranch", 11) + " git" }) : null)),
          !res.dirs.length ? h("div.p-note", { text: "No sub-folders" }) : null);
      } catch (err) { list.replaceChildren(h("div.p-note.err", { text: err.message })); }
    };
    let finished = false;
    const done = (path) => { finished = true; m.close(path); };
    pathInput.addEventListener("keydown", (e) => { if (e.key === "Enter") go(pathInput.value.trim()); });
    const m = modal({
      title: "Choose a workspace",
      body: h("div.folder-picker",
        recent.length ? h("div.fp-recent", h("div.fp-label", { text: "Recent" }),
          h("div.fp-chips", recent.map((p) => h("button.chip", { title: p, onclick: () => done(p) }, ico("folder", 13), h("span", { text: basename(p) }))))) : null,
        h("div.fp-bar",
          h("button.icon-btn", { title: "Home", html: icon("home", 15), onclick: () => go("") }),
          pathInput),
        list),
      actions: [{ label: "Cancel", value: null }, { label: "Use this folder", kind: "primary", run: () => done(current) }],
      onClose: (v) => resolve(finished ? v : null),
    });
    go(initial);
  });
}
