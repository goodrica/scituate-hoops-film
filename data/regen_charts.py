"""Re-render shot chart + heatmap for existing outputs without rerunning the pipeline."""
import json
import sys

import cv2

sys.path.insert(0, ".")
from src.visualize import heatmap, shot_chart

for clip in ("clip1_seeded", "clip2_seeded"):
    stats = json.load(open(f"outputs/{clip}/stats.json"))
    chart = shot_chart(stats)
    cv2.imwrite(f"outputs/{clip}/shot_chart.png", chart)
    cv2.imwrite(f"web/assets/{clip.replace('_seeded','')}_shot_chart.png", chart)
    # heatmap stays as-is (needs calibrated court); copy to web assets too
    hm = cv2.imread(f"outputs/{clip}/heatmap.png")
    if hm is not None:
        cv2.imwrite(f"web/assets/{clip.replace('_seeded','')}_heatmap.png", hm)
    json.dump(stats, open(f"web/assets/{clip.replace('_seeded','')}_stats.json", "w"), indent=2)
    print(clip, "charts re-rendered; shots:", [(s["frame"], s["result"]) for s in stats["shots"]])
