// Shared helpers for the Film Studio web viewer/seeder.
async function loadManifest() {
  const r = await fetch("assets/manifest.json");
  return r.json();
}

async function loadSportManifest(sport) {
  const r = await fetch(`assets/${sport}/manifest.json`);
  return r.json();
}

function navBar(active) {
  return `<nav><span class="brand">Film Studio</span>
    <a href="index.html" class="${active==='home'?'active':''}">Home</a>
    <a href="stats.html" class="${active==='stats'?'active':''}">Stats</a>
    <a href="seeder.html" class="${active==='seeder'?'active':''}">Web Seeder</a>
    <a href="sport.html?sport=soccer" class="${active==='soccer'?'active':''}">Soccer</a>
    <a href="sport.html?sport=baseball" class="${active==='baseball'?'active':''}">Baseball</a></nav>`;
}

function statsTable(stats, teamNames) {
  const rows = Object.entries(stats.teams || {}).map(([team, s]) => {
    const t = (teamNames && teamNames[team]) || team;
    return `<tr><td>${t}</td><td>${s.FGM}/${s.FGA}</td><td>${s["FG%"] ?? "—"}</td>
      <td>${s["3PM"]}/${s["3PA"]}</td><td>${s.off_rebounds}</td><td>${s.def_rebounds}</td>
      <td>${s.turnovers}</td><td>${s.steals}</td><td>${s.possessions ?? 0}</td><td>${s.empty_possessions ?? 0}</td></tr>`;
  }).join("");
  return `<table><tr><th>Team</th><th>FG</th><th>FG%</th><th>3PT</th><th>Off reb</th><th>Def reb</th>
    <th>TO</th><th>Stl</th><th>Poss</th><th>No-shot TO</th></tr>${rows}</table>`;
}

function sportStatsTable(stats, teamNames) {
  const teams = Object.entries(stats.teams || {});
  if (!teams.length) return '<p class="muted">no team stats yet</p>';
  const keys = [...new Set(teams.flatMap(([, s]) => Object.keys(s).filter(k => typeof s[k] === "number")))];
  if (!keys.length) return '<p class="muted">no team stats yet</p>';
  const rows = teams.map(([team, s]) => {
    const t = (teamNames && teamNames[team]) || team;
    return `<tr><td>${t}</td>${keys.map(k => `<td>${s[k] ?? "—"}</td>`).join("")}</tr>`;
  }).join("");
  return `<table><tr><th>Team</th>${keys.map(k => `<th>${k}</th>`).join("")}</tr>${rows}</table>`;
}

function eventLog(events) {
  if (!events || !events.length) return "no events detected";
  return events.map(e =>
    `<div><span class="badge">f${e.frame}</span>${e.type.toUpperCase()} — team ${e.team}, player ${e.player} ${e.detail || ""}</div>`
  ).join("");
}
