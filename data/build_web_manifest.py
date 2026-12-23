"""Build web/assets/manifest.json describing clips/games and their web assets.
Also builds per-sport section manifests (web/assets/<sport>/manifest.json) so each
sport gets its own section of the web viewer, with labels/event tags from its config.
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
assets = ROOT / "web" / "assets"
assets.mkdir(parents=True, exist_ok=True)


def sport_clip_entries(prefix: str, srcs: list[str], sport: str = "") -> list[dict]:
    clips = []
    for i, src in enumerate(srcs, start=1):
        entry = {
            "id": f"{prefix}{i}",
            "title": f"Clip {i} — {src}.mp4",
            "raw_video": f"assets/{prefix}/raw_{prefix}{i}.mp4",
            "annotated_video": f"assets/{prefix}/{prefix}{i}_annotated.mp4",
            "shot_chart": f"assets/{prefix}/{prefix}{i}_shot_chart.png",
            "heatmap": f"assets/{prefix}/{prefix}{i}_heatmap.png",
            "stats": f"assets/{prefix}/{prefix}{i}_stats.json",
            "events": f"assets/{prefix}/{prefix}{i}_events.json",
        }
        if sport == "baseball":  # baseball-only graphics from src/baseball_viz.py
            entry["pitch_chart"] = f"assets/{prefix}/{prefix}{i}_pitch_chart.png"
            entry["hit_heatmap"] = f"assets/{prefix}/{prefix}{i}_hit_heatmap.png"
            entry["pitching_stats"] = f"assets/{prefix}/{prefix}{i}_pitching_stats.png"
        clips.append(entry)
    return clips


def sport_config(sport: str) -> dict:
    path = ROOT / "configs" / "sports" / f"{sport}.yaml"
    return yaml.safe_load(path.read_text()) if path.exists() else {}


# Basketball section (unchanged): existing clips under web/assets/
clips = []
for i, src in enumerate(["20261205_140707", "20261205_140906"], start=1):
    clips.append({
        "id": f"clip{i}",
        "title": f"Clip {i} — {src}.mp4",
        "raw_video": f"assets/raw_clip{i}.mp4",
        "annotated_video": f"assets/clip{i}_annotated.mp4",
        "shot_chart": f"assets/clip{i}_shot_chart.png",
        "heatmap": f"assets/clip{i}_heatmap.png",
        "stats": f"assets/clip{i}_stats.json",
        "events": f"assets/clip{i}_events.json",
    })
manifest = {
    "sport": "basketball",
    "team_names": {"0": "Scituate", "1": "Cohasset"},
    "labels": ["ball", "rim", "referee", "our_player", "their_player", "coach",
               "court_point", "bench", "ignore"],
    "event_tags": ["steal", "traveling", "double_dribble", "foul", "made_shot",
                   "missed_shot", "rebound", "assist"],
    "clips": clips,
}
(assets / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("manifest written:", len(clips), "clips")

# Per-sport sections: each non-basketball sport gets its own manifest folder with
# labels/event tags from its config; clips are discovered from raw videos when present.
for sport in ("soccer", "baseball"):
    sport_dir = assets / sport
    sport_dir.mkdir(parents=True, exist_ok=True)
    cfg = sport_config(sport)
    prefix = "soclip" if sport == "soccer" else "bbclip"
    raws = sorted(p.stem for p in sport_dir.glob(f"raw_{prefix}*.mp4"))
    manifest = {
        "sport": sport,
        "team_names": {"0": "Scituate", "1": "Opponent"},
        "labels": list(cfg.get("labels", {})),
        "event_tags": cfg.get("event_tags", []),
        "clips": sport_clip_entries(prefix, raws, sport),
    }
    (sport_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{sport} manifest written:", len(manifest["clips"]), "clips")
