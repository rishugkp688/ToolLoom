// Line diffs (LCS) and a shared code/diff viewer with line-number gutters.
import { h } from "./util.js";
import { highlightLines } from "./highlight.js";

export function lineDiff(a, b) {
  const A = a === "" ? [] : a.split("\n");
  const B = b === "" ? [] : b.split("\n");
  const n = A.length, m = B.length;
  if (n * m > 4_000_000) {
    return [...A.map((t) => ({ t: "-", text: t })), ...B.map((t) => ({ t: "+", text: t }))];
  }
  const dp = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = A[i] === B[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const rows = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (A[i] === B[j]) { rows.push({ t: " ", text: A[i] }); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) rows.push({ t: "-", text: A[i++] });
    else rows.push({ t: "+", text: B[j++] });
  }
  while (i < n) rows.push({ t: "-", text: A[i++] });
  while (j < m) rows.push({ t: "+", text: B[j++] });
  return rows;
}

export function diffStats(rows) {
  let add = 0, del = 0;
  for (const r of rows) { if (r.t === "+") add++; else if (r.t === "-") del++; }
  return { add, del };
}

/** Parse `git diff` output into rows with line numbers. */
export function parseUnified(text) {
  const rows = [];
  let a = 0, b = 0;
  for (const line of String(text || "").split("\n")) {
    if (line.startsWith("diff --git") || line.startsWith("index ") || line.startsWith("--- ") ||
        line.startsWith("+++ ") || line.startsWith("new file") || line.startsWith("deleted file") ||
        line.startsWith("similarity") || line.startsWith("rename ")) continue;
    const hunk = line.match(/^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@(.*)/);
    if (hunk) { a = +hunk[1]; b = +hunk[2]; rows.push({ t: "@", text: line }); continue; }
    if (line.startsWith("+")) rows.push({ t: "+", text: line.slice(1), b: b++ });
    else if (line.startsWith("-")) rows.push({ t: "-", text: line.slice(1), a: a++ });
    else if (line.startsWith(" ")) rows.push({ t: " ", text: line.slice(1), a: a++, b: b++ });
    else if (line.startsWith("\\")) continue;
  }
  return rows;
}

/** Number rows that came from lineDiff, starting at `start`. */
export function numberRows(rows, start = 1) {
  let a = start, b = start;
  return rows.map((r) => r.t === "+" ? { ...r, b: b++ } : r.t === "-" ? { ...r, a: a++ } : { ...r, a: a++, b: b++ });
}

/** Collapse long runs of unchanged lines, keeping `ctx` lines of context. */
export function foldContext(rows, ctx = 3) {
  const keep = rows.map(() => false);
  rows.forEach((r, i) => {
    if (r.t !== " ") for (let k = Math.max(0, i - ctx); k <= Math.min(rows.length - 1, i + ctx); k++) keep[k] = true;
  });
  const out = [];
  let skipped = 0;
  rows.forEach((r, i) => {
    if (keep[i] || r.t === "@") {
      if (skipped) out.push({ t: "~", text: `${skipped} unchanged line${skipped > 1 ? "s" : ""}` });
      skipped = 0;
      out.push(r);
    } else skipped++;
  });
  if (skipped) out.push({ t: "~", text: `${skipped} unchanged line${skipped > 1 ? "s" : ""}` });
  return out;
}

export function diffView(rows, lang, { max = 600 } = {}) {
  const table = h("div.code-view.diff-view");
  const lines = highlightLines(rows.map((r) => (r.t === "@" || r.t === "~") ? "" : r.text).join("\n"), lang);
  const limit = Math.min(rows.length, max);
  for (let i = 0; i < limit; i++) {
    const r = rows[i];
    if (r.t === "@" || r.t === "~") {
      table.append(h("div.cv-row.cv-hunk", h("span.cv-num"), h("span.cv-num"), h("span.cv-code", { text: r.text })));
      continue;
    }
    const cls = r.t === "+" ? "cv-add" : r.t === "-" ? "cv-del" : "";
    table.append(h("div.cv-row", { class: cls },
      h("span.cv-num", { text: r.a ?? "" }), h("span.cv-num", { text: r.b ?? "" }),
      h("span.cv-sign", { text: r.t === " " ? "" : r.t }),
      h("span.cv-code", { html: lines[i] || " " })));
  }
  if (rows.length > limit) table.append(h("div.cv-more", { text: `… ${rows.length - limit} more lines` }));
  return table;
}

export function codeView(text, lang, { start = 1, max = 800 } = {}) {
  const view = h("div.code-view");
  const all = String(text).split("\n");
  if (all.length > 1 && all[all.length - 1] === "") all.pop();
  const render = (count) => {
    view.innerHTML = "";
    const lines = highlightLines(all.slice(0, count).join("\n"), lang);
    lines.forEach((html, i) => view.append(h("div.cv-row",
      h("span.cv-num", { text: start + i }), h("span.cv-code", { html: html || " " }))));
    if (all.length > count) {
      view.append(h("button.cv-more", { text: `Show all ${all.length} lines`, onclick: () => render(all.length) }));
    }
  };
  render(Math.min(all.length, max));
  return view;
}
