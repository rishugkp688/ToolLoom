import { highlight } from "./highlight.js";
import { h, copyText } from "./util.js";
import { icon } from "./icons.js";

const md = window.markdownit({
  html: false,
  linkify: true,
  breaks: false,
  highlight: (code, lang) => highlight(code, lang),
});

// Open links in a new tab, safely.
const defaultLink = md.renderer.rules.link_open || ((t, i, o, e, s) => s.renderToken(t, i, o));
md.renderer.rules.link_open = (tokens, idx, options, env, self) => {
  tokens[idx].attrSet("target", "_blank");
  tokens[idx].attrSet("rel", "noopener noreferrer");
  return defaultLink(tokens, idx, options, env, self);
};

// Images load only from this origin (or inline data:/blob:). Model text can be steered
// by a prompt injection, and a remote image URL would send data out on render.
export function safeImageSrc(src) {
  try {
    const url = new URL(src, location.href);
    if (url.protocol === "data:") return /^data:image\//i.test(String(src).trim());
    return url.origin === location.origin;  // also blob: URLs created by this page
  } catch { return false; }
}
const defaultImage = md.renderer.rules.image;
md.renderer.rules.image = (tokens, idx, options, env, self) => {
  const token = tokens[idx];
  const src = token.attrGet("src") || "";
  if (safeImageSrc(src)) return defaultImage(tokens, idx, options, env, self);
  const esc = md.utils.escapeHtml;
  const alt = self.renderInlineAsText(token.children || [], options, env) || "image";
  return `<a class="blocked-img" href="${esc(src)}" target="_blank" rel="noopener noreferrer" title="Remote image not loaded: ${esc(src)}">[${esc(alt)}]</a>`;
};

export function renderMarkdown(el, text) {
  el.innerHTML = md.render(text || "");
  for (const pre of el.querySelectorAll("pre")) {
    if (pre.parentElement.classList.contains("codeblock")) continue;
    const code = pre.querySelector("code");
    const lang = ((code && code.className.match(/language-(\S+)/)) || [])[1] || "";
    const wrap = h("div.codeblock");
    const head = h("div.codeblock-head", h("span", { text: lang || "text" }),
      h("button.cb-copy", { html: icon("copy", 13) + "<span>Copy</span>", onclick: () => copyText(code ? code.textContent : pre.textContent) }));
    pre.replaceWith(wrap);
    wrap.append(head, pre);
  }
  for (const table of el.querySelectorAll("table")) {
    if (!table.parentElement.classList.contains("table-wrap")) {
      const wrap = h("div.table-wrap");
      table.replaceWith(wrap);
      wrap.append(table);
    }
  }
}

export function markdownToHtml(text) {
  return md.render(text || "");
}
