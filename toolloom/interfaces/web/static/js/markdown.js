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
