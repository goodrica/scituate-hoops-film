"""Aggregate events into team stats: shot %, rebounds, turnovers, shot list."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


TURNOVER_TAGS = {"steal", "traveling", "double_dribble"}


def compute_stats(events: list, three_pt_radius_ft: float = 23.75,
                  hoop_court_xy: tuple[float, float] = (5.25, 25.0),
                  possessions: list | None = None) -> dict:
    teams = sorted({e.team for e in events if e.team is not None})
    stats = {t: {"FGM": 0, "FGA": 0, "3PM": 0, "3PA": 0, "off_rebounds": 0, "def_rebounds": 0,
                 "turnovers": 0, "steals": 0, "possessions": 0, "empty_possessions": 0}
             for t in teams}
    tags: dict[str, int] = {}
    for e in events:
        if getattr(e, "detail", "") == "human":
            tags[e.type] = tags.get(e.type, 0) + 1
            if e.type in TURNOVER_TAGS and e.team is not None:
                stats[e.team]["turnovers"] += 1
                if e.type == "steal":
                    stats[e.team]["steals"] += 1
    if possessions:
        for p in possessions:
            t = p.get("team")
            if t not in stats:
                continue
            stats[t]["possessions"] += 1
            # had the ball, never shot, and the other team got it -> empty possession
            if p.get("outcome") == "turnover" and not p.get("shot"):
                stats[t]["empty_possessions"] += 1
    shots = []
    for e in events:
        if e.team is None:
            continue
        s = stats[e.team]
        if e.type == "shot":
            s["FGA"] += 1
            is_three = False
            if e.court_xy is not None:
                dx = e.court_xy[0] - hoop_court_xy[0]
                dy = e.court_xy[1] - hoop_court_xy[1]
                is_three = (dx * dx + dy * dy) ** 0.5 >= three_pt_radius_ft
            if is_three:
                s["3PA"] += 1
            shots.append({"frame": e.frame, "team": e.team, "player": e.player,
                          "court_xy": e.court_xy, "px": getattr(e, "px", None),
                          "result": "unknown", "is_three": is_three})
        elif e.type == "make":
            s["FGM"] += 1
            if shots:
                shots[-1]["result"] = "make"
            if shots and shots[-1]["is_three"]:
                s["3PM"] += 1
        elif e.type == "miss":
            if shots:
                shots[-1]["result"] = "miss"
        elif e.type == "rebound":
            if e.detail == "offensive":
                s["off_rebounds"] += 1
            else:
                s["def_rebounds"] += 1
        elif e.type == "turnover":
            s["turnovers"] += 1
        elif e.type == "steal":
            s["steals"] += 1
    for t in stats:
        s = stats[t]
        s["FG%"] = round(s["FGM"] / s["FGA"], 3) if s["FGA"] else None
        s["3P%"] = round(s["3PM"] / s["3PA"], 3) if s["3PA"] else None
        s["rebounds"] = s["off_rebounds"] + s["def_rebounds"]
    return {"teams": stats, "shots": shots, "tags": tags}


def write_outputs(stats: dict, events: list, out_dir: str | Path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)
    with open(out / "events.json", "w") as f:
        json.dump([{k: v for k, v in e.__dict__.items()} for e in events], f, indent=2, default=str)
    # CSV: one row per team
    with open(out / "team_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["team", "FGM", "FGA", "FG%", "3PM", "3PA", "3P%", "off_reb", "def_reb",
                    "rebounds", "turnovers", "steals", "possessions", "empty_possessions"])
        for t, s in stats["teams"].items():
            w.writerow([t, s["FGM"], s["FGA"], s["FG%"], s["3PM"], s["3PA"], s["3P%"],
                        s["off_rebounds"], s["def_rebounds"], s["rebounds"], s["turnovers"], s["steals"],
                        s["possessions"], s["empty_possessions"]])
    with open(out / "tags.json", "w") as f:
        json.dump(stats.get("tags", {}), f, indent=2)
    # CSV: shot list
    with open(out / "shots.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "team", "player", "x_ft", "y_ft", "result", "is_three"])
        for sh in stats["shots"]:
            xy = sh["court_xy"] or ("", "")
            w.writerow([sh["frame"], sh["team"], sh["player"], xy[0] if xy else "", xy[1] if xy else "",
                        sh["result"], sh["is_three"]])
