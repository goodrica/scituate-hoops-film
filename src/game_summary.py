"""Merge per-chunk outputs of one game into a single game-level summary:
combined stats, event log (absolute frames), shot chart, heatmap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .visualize import heatmap, shot_chart


def merge_game(chunks_dir: str, out_dir: str, sport: str = "basketball"):
    chunks_dir = Path(chunks_dir)
    manifest = json.loads((chunks_dir / "manifest.json").read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_events = []
    merged_teams: dict = {}
    merged_players: dict = {}
    all_shots = []
    tag_counts: dict = {}
    for ch in manifest["chunks"]:
        cdir = Path(ch["file"]).parent
        name = Path(ch["file"]).stem
        # pipeline is usually run per chunk with --out outputs/<game>_<chunk>
        cand = [Path("outputs") / f"{manifest['game']}_{name}", cdir / "outputs" / name]
        stats = None
        for c in cand:
            if (c / "stats.json").exists():
                stats = json.loads((c / "stats.json").read_text())
                ev = json.loads((c / "events.json").read_text())
                break
        if stats is None:
            print(f"  (no output for {name}, skipping)")
            continue
        off = ch["start_frame"]
        for e in ev:
            e["frame"] += off
            all_events.append(e)
        for t, s in stats["teams"].items():
            if sport == "soccer":
                m = merged_teams.setdefault(t, {})
                for k, v in s.items():
                    if isinstance(v, list):
                        m.setdefault(k, [0] * len(v))
                        m[k] = [a + b for a, b in zip(m[k], v)]
                    elif isinstance(v, (int, float)):
                        m[k] = m.get(k, 0) + v
            else:
                m = merged_teams.setdefault(t, {"FGM": 0, "FGA": 0, "3PM": 0, "3PA": 0, "off_rebounds": 0,
                                                "def_rebounds": 0, "turnovers": 0, "steals": 0, "blocks": 0,
                                                "possessions": 0, "empty_possessions": 0})
                for k in m:
                    m[k] += s.get(k, 0)
        for sh in stats["shots"]:
            sh["frame"] += off
            all_shots.append(sh)
        for pid, p in stats.get("players", {}).items():
            m = merged_players.setdefault(pid, {"team": p.get("team"), "distance_m": 0.0, "top_speed_mps": 0.0})
            m["distance_m"] += p.get("distance_m", 0.0)
            m["top_speed_mps"] = max(m["top_speed_mps"], p.get("top_speed_mps", 0.0))
        for tag, n in stats.get("tags", {}).items():
            tag_counts[tag] = tag_counts.get(tag, 0) + n

    if sport == "soccer":
        total_frames = 0
        for t, s in merged_teams.items():
            total_frames += s.get("possession_frames", 0)
        for t, s in merged_teams.items():
            f = s.get("possession_frames", 0)
            s["possession_pct"] = round(f / total_frames, 3) if total_frames else None
            s["xg"] = round(s.get("xg", 0.0), 3)
            pa = s.get("pass_attempts", 0)
            s["pass_accuracy"] = round(s.get("passes", 0) / pa, 3) if pa else None
        field = {"type": "pitch", "length_m": 105.0, "width_m": 68.0}
    else:
        for t, s in merged_teams.items():
            s["FG%"] = round(s["FGM"] / s["FGA"], 3) if s["FGA"] else None
            s["rebounds"] = s["off_rebounds"] + s["def_rebounds"]
        field = None
    game_stats = {"game": manifest["game"], "teams": merged_teams, "shots": all_shots,
                  "players": merged_players, "tags": tag_counts}
    (out / "stats.json").write_text(json.dumps(game_stats, indent=2))
    (out / "events.json").write_text(json.dumps(all_events, indent=2))
    cv2.imwrite(str(out / "shot_chart.png"), shot_chart(game_stats, field=field))
    print(json.dumps(game_stats["teams"], indent=2))
    print(f"game summary -> {out} ({len(all_events)} events, {len(all_shots)} shots)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True, help="data/chunks/<game> dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sport", default="basketball", choices=["basketball", "soccer", "baseball"])
    a = ap.parse_args()
    merge_game(a.chunks, a.out, a.sport)
