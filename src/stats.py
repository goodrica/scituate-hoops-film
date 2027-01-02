"""Aggregate events into team stats: shot %, rebounds, turnovers, shot list."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


TURNOVER_TAGS = {"steal", "traveling", "double_dribble"}


def compute_stats(events: list, three_pt_radius_ft: float = 23.75,
                  hoop_court_xy: tuple[float, float] = (5.25, 25.0),
                  possessions: list | None = None, player_tracks: dict | None = None,
                  teams: dict | None = None, fps: float = 30.0) -> dict:
    teams_map = teams or {}
    team_ids = sorted({e.team for e in events if e.team is not None})
    stats = {t: {"FGM": 0, "FGA": 0, "3PM": 0, "3PA": 0, "off_rebounds": 0, "def_rebounds": 0,
                 "turnovers": 0, "steals": 0, "blocks": 0, "possessions": 0, "empty_possessions": 0}
             for t in team_ids}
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
        elif e.type == "block":
            s["blocks"] += 1
            if shots:
                shots[-1]["result"] = "blocked"
    for t in stats:
        s = stats[t]
        s["FG%"] = round(s["FGM"] / s["FGA"], 3) if s["FGA"] else None
        s["3P%"] = round(s["3PM"] / s["3PA"], 3) if s["3PA"] else None
        s["rebounds"] = s["off_rebounds"] + s["def_rebounds"]
    players = {}
    if player_tracks:
        for tid, pts in player_tracks.items():
            if len(pts) < 2:
                continue
            dist = 0.0
            top = 0.0
            for (f0, x0, y0), (f1, x1, y1) in zip(pts, pts[1:]):
                dt = max(1e-6, (f1 - f0) / fps)
                d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                dist += d
                top = max(top, d / dt)
            players[tid] = {"team": teams_map.get(tid), "distance_ft": round(dist, 1),
                            "top_speed_ft_s": round(top, 2)}
    return {"teams": stats, "shots": shots, "players": players, "tags": tags}


def compute_soccer_stats(events: list, possessions: list | None = None,
                         player_tracks: dict | None = None, teams: dict | None = None,
                         fps: float = 30.0, length_m: float = 105.0) -> dict:
    """Aggregate soccer events into team stats: shots, xG, passes, duels, possession.

    player_tracks: {track_id: [(frame, x_m, y_m), ...]} in pitch meters for
    per-player physical stats (distance, top speed). Requires a calibrated mapper.
    """
    teams_map = teams or {}
    team_ids = sorted({e.team for e in events if e.team is not None})
    stats = {t: {"shots": 0, "shots_on_target": 0, "goals": 0, "xg": 0.0,
                 "passes": 0, "pass_attempts": 0, "duels_won": 0, "tackles": 0,
                 "interceptions": 0, "possession_frames": 0, "possession_pct": None,
                 "possession_thirds": [0, 0, 0]}
             for t in team_ids}
    tags: dict[str, int] = {}
    shots = []
    for e in events:
        if getattr(e, "detail", "") == "human":
            tags[e.type] = tags.get(e.type, 0) + 1
            continue
        if e.team is None or e.team not in stats:
            continue
        s = stats[e.team]
        if e.type == "pass":
            s["passes"] += 1
            s["pass_attempts"] += 1
        elif e.type == "duel":
            s["duels_won"] += 1
            if e.detail == "interception":
                s["interceptions"] += 1
            else:
                s["tackles"] += 1
        elif e.type == "shot":
            s["shots"] += 1
            s["xg"] += e.xg or 0.0
            shots.append({"frame": e.frame, "team": e.team, "player": e.player,
                          "field_xy": e.court_xy, "px": getattr(e, "px", None),
                          "result": "unknown", "xg": e.xg})
        elif e.type == "goal":
            s["goals"] += 1
            s["shots_on_target"] += 1
            if shots:
                shots[-1]["result"] = "goal"
        elif e.type == "on_target":
            s["shots_on_target"] += 1
            if shots:
                shots[-1]["result"] = "on_target"
        elif e.type == "off_target":
            if shots:
                shots[-1]["result"] = "off_target"
    if possessions:
        total_frames = 0
        for p in possessions:
            t = p.get("team")
            if t not in stats:
                continue
            dur = max(0, (p.get("end") or p["start"]) - p["start"])
            stats[t]["possession_frames"] += dur
            total_frames += dur
            xy = p.get("start_xy")
            if xy is not None:
                third = min(2, max(0, int(xy[0] / (length_m / 3.0))))
                stats[t]["possession_thirds"][third] += 1
        for t in stats:
            f = stats[t]["possession_frames"]
            stats[t]["possession_pct"] = round(f / total_frames, 3) if total_frames else None
    total_duels = sum(s["duels_won"] for s in stats.values())
    for t in stats:
        s = stats[t]
        s["xg"] = round(s["xg"], 3)
        # a duel won by an opponent is a failed pass for this team
        s["pass_attempts"] = s["passes"] + (total_duels - s["duels_won"])
        s["pass_accuracy"] = round(s["passes"] / s["pass_attempts"], 3) if s["pass_attempts"] else None
    players = {}
    if player_tracks:
        for tid, pts in player_tracks.items():
            if len(pts) < 2:
                continue
            dist = 0.0
            top = 0.0
            for (f0, x0, y0), (f1, x1, y1) in zip(pts, pts[1:]):
                dt = max(1e-6, (f1 - f0) / fps)
                d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
                dist += d
                top = max(top, d / dt)
            players[tid] = {"team": teams_map.get(tid), "distance_m": round(dist, 1),
                            "top_speed_mps": round(top, 2)}
    return {"teams": stats, "shots": shots, "players": players, "tags": tags}


def write_soccer_outputs(stats: dict, events: list, out_dir: str | Path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2, default=str)
    with open(out / "events.json", "w") as f:
        json.dump([{k: v for k, v in e.__dict__.items()} for e in events], f, indent=2, default=str)
    with open(out / "team_stats.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["team", "shots", "shots_on_target", "goals", "xG", "passes", "pass_attempts",
                    "pass_accuracy", "duels_won", "tackles", "interceptions",
                    "possession_pct", "poss_def", "poss_mid", "poss_att"])
        for t, s in stats["teams"].items():
            w.writerow([t, s["shots"], s["shots_on_target"], s["goals"], s["xg"], s["passes"],
                        s["pass_attempts"], s["pass_accuracy"], s["duels_won"], s["tackles"],
                        s["interceptions"], s["possession_pct"], *s["possession_thirds"]])
    with open(out / "shots.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "team", "player", "x_m", "y_m", "result", "xG"])
        for sh in stats["shots"]:
            xy = sh["field_xy"] or ("", "")
            w.writerow([sh["frame"], sh["team"], sh["player"], xy[0] if xy else "", xy[1] if xy else "",
                        sh["result"], sh["xg"] if sh["xg"] is not None else ""])
    with open(out / "players.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player", "team", "distance_m", "top_speed_mps"])
        for tid, p in stats.get("players", {}).items():
            w.writerow([tid, p["team"], p["distance_m"], p["top_speed_mps"]])
    with open(out / "tags.json", "w") as f:
        json.dump(stats.get("tags", {}), f, indent=2)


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
                    "rebounds", "turnovers", "steals", "blocks", "possessions", "empty_possessions"])
        for t, s in stats["teams"].items():
            w.writerow([t, s["FGM"], s["FGA"], s["FG%"], s["3PM"], s["3PA"], s["3P%"],
                        s["off_rebounds"], s["def_rebounds"], s["rebounds"], s["turnovers"], s["steals"],
                        s["blocks"], s["possessions"], s["empty_possessions"]])
    if stats.get("players"):
        with open(out / "players.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["player", "team", "distance_ft", "top_speed_ft_s"])
            for tid, p in stats["players"].items():
                w.writerow([tid, p["team"], p["distance_ft"], p["top_speed_ft_s"]])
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
