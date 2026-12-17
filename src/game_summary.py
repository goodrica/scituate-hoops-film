"""Merge per-chunk outputs of one game into a single game-level summary:
combined stats, event log (absolute frames), shot chart, heatmap."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .visualize import heatmap, shot_chart


def merge_game(chunks_dir: str, out_dir: str):
    chunks_dir = Path(chunks_dir)
    manifest = json.loads((chunks_dir / "manifest.json").read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_events = []
    merged_teams: dict = {}
    all_shots = []
    tag_counts: dict = {}
    for ch in manifest["chunks"]:
        cdir = Path(ch["file"]).parent
        name = Path(ch["file"]).stem
        stats_p = cdir / ".." / ".." / "outputs" / f"{manifest['game']}_{name}"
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
            m = merged_teams.setdefault(t, {"FGM": 0, "FGA": 0, "3PM": 0, "3PA": 0, "off_rebounds": 0,
                                            "def_rebounds": 0, "turnovers": 0, "steals": 0,
                                            "possessions": 0, "empty_possessions": 0})
            for k in m:
                m[k] += s.get(k, 0)
        for sh in stats["shots"]:
            sh["frame"] += off
            all_shots.append(sh)
        for tag, n in stats.get("tags", {}).items():
            tag_counts[tag] = tag_counts.get(tag, 0) + n

    for t, s in merged_teams.items():
        s["FG%"] = round(s["FGM"] / s["FGA"], 3) if s["FGA"] else None
        s["rebounds"] = s["off_rebounds"] + s["def_rebounds"]
    game_stats = {"game": manifest["game"], "teams": merged_teams, "shots": all_shots, "tags": tag_counts}
    (out / "stats.json").write_text(json.dumps(game_stats, indent=2))
    (out / "events.json").write_text(json.dumps(all_events, indent=2))
    cv2.imwrite(str(out / "shot_chart.png"), shot_chart(game_stats))
    print(json.dumps(game_stats["teams"], indent=2))
    print(f"game summary -> {out} ({len(all_events)} events, {len(all_shots)} shots)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True, help="data/chunks/<game> dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    merge_game(a.chunks, a.out)
