"""Build web/assets/manifest.json describing clips/games and their web assets."""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
assets = ROOT / "web" / "assets"

clips = []
for i, src in enumerate(["20261205_140707", "20261205_140906"], start=1):
    entry = {
        "id": f"clip{i}",
        "title": f"Clip {i} — {src}.mp4",
        "raw_video": f"assets/raw_clip{i}.mp4",
        "annotated_video": f"assets/clip{i}_annotated.mp4",
        "shot_chart": f"assets/clip{i}_shot_chart.png",
        "heatmap": f"assets/clip{i}_heatmap.png",
        "stats": f"assets/clip{i}_stats.json",
        "events": f"assets/clip{i}_events.json",
    }
    clips.append(entry)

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
