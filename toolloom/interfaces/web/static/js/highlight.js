// A small, dependency-free syntax highlighter. Good enough for reading code in a
// chat; it tokenizes comments, strings, numbers, keywords, literals and calls.
import { escapeHtml } from "./util.js";

const KW = {
  python: "and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield match case",
  javascript: "async await break case catch class const continue debugger default delete do else export extends finally for from function if import in instanceof let new of return static super switch this throw try typeof var void while with yield",
  typescript: "abstract as async await break case catch class const continue declare default delete do else enum export extends finally for from function if implements import in instanceof interface keyof let namespace new of private protected public readonly return static super switch this throw try type typeof var void while with yield",
  bash: "if then else elif fi for while until do done case esac in function return local export source alias unset set echo cd exit",
  go: "break case chan const continue default defer else fallthrough for func go goto if import interface map package range return select struct switch type var",
  rust: "as async await break const continue crate dyn else enum extern fn for if impl in let loop match mod move mut pub ref return self Self static struct super trait type unsafe use where while",
  java: "abstract assert break case catch class const continue default do else enum extends final finally for if implements import instanceof interface native new package private protected public return static super switch synchronized this throw throws try void volatile while val var fun when object",
  c: "auto break case char const continue default do double else enum extern float for goto if inline int long register return short signed sizeof static struct switch typedef union unsigned void volatile while class namespace public private protected template typename using virtual new delete",
  sql: "select from where and or not insert into values update set delete create table drop alter index join left right inner outer on group by order having limit offset as distinct union all case when then else end primary key foreign references null is in like between exists",
  ruby: "def end if elsif else unless while until for in do return class module self nil true false yield begin rescue ensure require",
  php: "function return if else elseif foreach for while echo class public private protected new use namespace static array",
  swift: "func let var if else guard return struct class enum protocol extension import for in while switch case self",
  lua: "and break do else elseif end false for function if in local nil not or repeat return then true until while",
};
const LIT = "true false null undefined None True False nil NaN Infinity self this";

const COMMENTS = {
  python: ["#"], bash: ["#"], yaml: ["#"], toml: ["#"], ruby: ["#"], sql: ["--"], lua: ["--"],
};

function buildRegex(lang) {
  const line = COMMENTS[lang] || ["//"];
  const parts = [];
  const lineComment = line.map((c) => c.replace(/[-/\\^$*+?.()|[\]{}]/g, "\\$&")).join("|");
  const block = ["python", "bash", "yaml", "toml", "ruby", "sql", "lua"].includes(lang) ? "" : "\\/\\*[\\s\\S]*?\\*\\/|";
  parts.push(`(?<comment>${block}(?:${lineComment})[^\\n]*)`);
  const triple = lang === "python" ? `"""[\\s\\S]*?"""|'''[\\s\\S]*?'''|` : "";
  const tpl = ["javascript", "typescript", "go"].includes(lang) ? "|`(?:[^`\\\\]|\\\\.)*`" : "";
  parts.push(`(?<string>${triple}[rbfuRBFU]{0,2}"(?:[^"\\\\\\n]|\\\\.)*"|[rbfuRBFU]{0,2}'(?:[^'\\\\\\n]|\\\\.)*'${tpl})`);
  parts.push(`(?<number>\\b(?:0x[\\da-fA-F_]+|\\d[\\d_]*(?:\\.\\d+)?(?:e[+-]?\\d+)?)\\b)`);
  if (lang === "python") parts.push(`(?<decorator>@[\\w.]+)`);
  const kws = (KW[lang] || KW.javascript).split(" ");
  parts.push(`(?<keyword>\\b(?:${kws.join("|")})\\b)`);
  parts.push(`(?<literal>\\b(?:${LIT.split(" ").join("|")})\\b)`);
  parts.push(`(?<fn>\\b[A-Za-z_$][\\w$]*(?=\\s*\\())`);
  if (lang === "bash") parts.push(`(?<variable>\\$\\{?[\\w@#?*!-]+\\}?)`);
  return new RegExp(parts.join("|"), lang === "sql" ? "gi" : "g");
}

const cache = {};
const ALIASES = { js: "javascript", jsx: "javascript", ts: "typescript", tsx: "typescript", py: "python", sh: "bash", shell: "bash", zsh: "bash", console: "bash", golang: "go", rs: "rust", kotlin: "java", cpp: "c", "c++": "c", csharp: "c", cs: "c", yml: "yaml", rb: "ruby", htm: "html", xml: "html", svg: "html", patch: "diff" };

function tokenize(code, re) {
  let out = "", last = 0;
  re.lastIndex = 0;
  let m;
  while ((m = re.exec(code))) {
    if (m[0] === "") { re.lastIndex++; continue; }
    out += escapeHtml(code.slice(last, m.index));
    const kind = Object.keys(m.groups).find((k) => m.groups[k] !== undefined);
    out += `<span class="tk-${kind}">${escapeHtml(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + escapeHtml(code.slice(last));
}

function highlightHtml(code) {
  const re = /(?<comment><!--[\s\S]*?-->)|(?<tag><\/?[\w:-]+|\/?>)|(?<attr>\b[\w:-]+(?==))|(?<string>"[^"]*"|'[^']*')/g;
  return tokenize(code, re);
}

function highlightCss(code) {
  const re = /(?<comment>\/\*[\s\S]*?\*\/)|(?<string>"[^"]*"|'[^']*')|(?<keyword>@[\w-]+|![\w]+)|(?<attr>[\w-]+(?=\s*:[^;{]*[;}]))|(?<number>#[\da-fA-F]{3,8}\b|-?\d*\.?\d+(?:px|em|rem|%|vh|vw|s|ms|deg|fr)?\b)|(?<fn>[\w-]+(?=\())/g;
  return tokenize(code, re);
}

function highlightJson(code) {
  const re = /(?<attr>"(?:[^"\\]|\\.)*"(?=\s*:))|(?<string>"(?:[^"\\]|\\.)*")|(?<number>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|(?<literal>\btrue\b|\bfalse\b|\bnull\b)/g;
  return tokenize(code, re);
}

function highlightYaml(code) {
  const re = /(?<comment>#[^\n]*)|(?<attr>^[\t ]*-?[\t ]*[\w.-]+(?=\s*:))|(?<string>"[^"\n]*"|'[^'\n]*')|(?<number>\b\d+(?:\.\d+)?\b)|(?<literal>\b(?:true|false|null|yes|no)\b)/gm;
  return tokenize(code, re);
}

function highlightDiff(code) {
  return code.split("\n").map((l) => {
    const cls = l.startsWith("+") ? "tk-ins" : l.startsWith("-") ? "tk-del" : l.startsWith("@@") ? "tk-keyword" : "";
    return cls ? `<span class="${cls}">${escapeHtml(l)}</span>` : escapeHtml(l);
  }).join("\n");
}

export function highlight(code, lang) {
  lang = ALIASES[(lang || "").toLowerCase()] || (lang || "").toLowerCase();
  if (!lang || lang === "text" || lang === "plain" || lang === "markdown" || lang === "md") return escapeHtml(code);
  if (code.length > 200_000) return escapeHtml(code);
  if (lang === "html") return highlightHtml(code);
  if (lang === "css") return highlightCss(code);
  if (lang === "json") return highlightJson(code);
  if (lang === "yaml" || lang === "toml") return highlightYaml(code);
  if (lang === "diff") return highlightDiff(code);
  const key = KW[lang] || COMMENTS[lang] ? lang : "javascript";
  cache[key] = cache[key] || buildRegex(key);
  return tokenize(code, cache[key]);
}

/** Highlight then split into per-line HTML, keeping spans balanced across lines. */
export function highlightLines(code, lang) {
  const html = highlight(code, lang);
  const lines = [];
  let open = [];
  for (const raw of html.split("\n")) {
    let line = open.map((c) => `<span class="${c}">`).join("") + raw;
    const re = /<span class="([^"]+)">|<\/span>/g;
    let m;
    while ((m = re.exec(raw))) {
      if (m[1]) open.push(m[1]); else open.pop();
    }
    line += "</span>".repeat(open.length);
    lines.push(line);
  }
  return lines;
}
