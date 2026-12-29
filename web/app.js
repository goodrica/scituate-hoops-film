// Shared helpers for the Film Studio web viewer/seeder.
async function loadManifest() {
  const r = await fetch("assets/manifest.json");
  return r.json();
}

const NAV_ITEMS = [
  { key: "home",   href: "index.html",  icon: "⌂", label: "Home" },
  { key: "stats",  href: "stats.html",  icon: "▤", label: "Stats" },
  { key: "seeder", href: "seeder.html", icon: "◎", label: "Web Seeder" },
];

function appShell(active, title, sub) {
  const links = NAV_ITEMS.map(n =>
    `<a class="nav-link${n.key === active ? " active" : ""}" href="${n.href}">` +
    `<span class="nav-icon">${n.icon}</span><span class="nav-label">${n.label}</span></a>`
  ).join("");
  return `<div class="app-shell">
  <aside class="sidebar" id="sidebar">
    <div class="brand"><span class="brand-mark">🏀</span><span class="brand-text">Film Studio</span></div>
    <nav>${links}</nav>
    <button class="btn btn-ghost btn-sm sidebar-toggle" id="sidebarToggle" title="Collapse sidebar">«</button>
  </aside>
  <div class="app-main">
    <header class="topbar">
      <div class="topbar-context">
        <span class="topbar-title">${title}</span>
        ${sub ? `<span class="topbar-sub">${sub}</span>` : ""}
      </div>
      <div class="topbar-spacer"></div>
      <button class="btn btn-ghost btn-sm" id="themeToggle" title="Toggle light/dark">☀ Light</button>
    </header>
    <main class="content" id="content">`;
}

function shellClose() { return `</main></div></div>`; }

function wireShell() {
  const sb = document.getElementById("sidebar");
  const tgl = document.getElementById("sidebarToggle");
  const collapsed = localStorage.getItem("sidebarCollapsed") === "1";
  sb.classList.toggle("collapsed", collapsed);
  tgl.textContent = collapsed ? "»" : "«";
  tgl.onclick = () => {
    const now = sb.classList.toggle("collapsed");
    localStorage.setItem("sidebarCollapsed", now ? "1" : "0");
    tgl.textContent = now ? "»" : "«";
  };
  const tt = document.getElementById("themeToggle");
  const paint = () => {
    const dark = (document.documentElement.dataset.theme || "dark") === "dark";
    tt.textContent = dark ? "☀ Light" : "🌙 Dark";
  };
  paint();
  tt.onclick = () => {
    const t = (document.documentElement.dataset.theme || "dark") === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = t;
    localStorage.setItem("theme", t);
    paint();
  };
}

function toast(msg, type) {
  let region = document.querySelector(".toast-region");
  if (!region) {
    region = document.createElement("div");
    region.className = "toast-region";
    document.body.appendChild(region);
  }
  const el = document.createElement("div");
  el.className = "toast" + (type ? " " + type : "");
  el.textContent = msg;
  region.appendChild(el);
  setTimeout(() => el.remove(), 3200);
}

function skeletonCard() {
  return `<div class="card"><div class="skeleton" style="height:20px;width:40%;margin-bottom:12px"></div>
    <div class="skeleton" style="height:220px"></div></div>`;
}

function statsTable(stats, teamNames) {
  const rows = Object.entries(stats.teams || {}).map(([team, s]) => {
    const t = (teamNames && teamNames[team]) || team;
    return `<tr><td>${t}</td><td>${s.FGM}/${s.FGA}</td><td>${s["FG%"] ?? "—"}</td>
      <td>${s["3PM"]}/${s["3PA"]}</td><td>${s.off_rebounds}</td><td>${s.def_rebounds}</td>
      <td>${s.turnovers}</td><td>${s.steals}</td><td>${s.possessions ?? 0}</td><td>${s.empty_possessions ?? 0}</td></tr>`;
  }).join("");
  return `<div class="table-wrap"><table><thead><tr><th>Team</th><th>FG</th><th>FG%</th><th>3PT</th><th>Off reb</th><th>Def reb</th>
    <th>TO</th><th>Stl</th><th>Poss</th><th>No-shot TO</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function eventLog(events) {
  if (!events || !events.length) return `<div class="events"><div class="event-row muted">no events detected</div></div>`;
  return `<div class="events">` + events.map(e =>
    `<div class="event-row"><span class="badge badge-primary">f${e.frame}</span><span>${e.type.toUpperCase()} — team ${e.team}, player ${e.player} ${e.detail || ""}</span></div>`
  ).join("") + `</div>`;
}
