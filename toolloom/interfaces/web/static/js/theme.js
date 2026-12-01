// Apply the theme before first paint (no flash).
try {
  const p = JSON.parse(localStorage.getItem("toolloom.prefs") || "{}");
  const t = p.theme && p.theme !== "system" ? p.theme
    : (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark");
  document.documentElement.dataset.theme = t;
  if (p.sidebar === false) document.documentElement.classList.add("no-sidebar");
  document.documentElement.style.setProperty("--thread-w", { normal: "820px", wide: "1080px", full: "100%" }[p.width || "wide"]);
} catch (_) { document.documentElement.dataset.theme = "dark"; }
