"""Render all baseball graphics with synthetic data and verify the PNGs land.
Run: python data/test_baseball_viz.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.baseball_viz import (BallEye, collect_hits, collect_pitches, draw_diamond_full,
                              hit_heatmap, pitch_chart, pitching_stats_card, summarize_pitching)


class FakeEvent:
    def __init__(self, type, frame, detail=None, px=None):
        self.type, self.frame, self.detail, self.px = type, frame, detail, px


out = Path(__file__).parent.parent / "outputs" / "test_baseball_viz"
out.mkdir(parents=True, exist_ok=True)

# synthetic pitch sequence: outside ball, down-the-middle strike, swinging strike, foul
events = [
    FakeEvent("ball", 10, {"x": -1.1, "y": 2.0, "result": "ball"}),
    FakeEvent("strike", 40, {"x": 0.05, "y": 2.5, "result": "strike"}),
    FakeEvent("swinging_strike", 70, {"x": 0.9, "y": 3.9, "result": "swinging_strike"}),
    FakeEvent("ball", 100, {"x": 0.4, "y": 1.0, "result": "ball"}),
    FakeEvent("strike", 130, {"x": -0.02, "y": 2.6, "result": "strike", "approx": True}, px=(640, 360)),
    FakeEvent("hit", 160, {"fx": 40.0, "fy": 120.0, "result": "in_play"}),
    FakeEvent("home_run", 200, {"fx": 0.0, "fy": 260.0, "result": "in_play"}, px=(960, 200)),
]
pitches = collect_pitches(events, 1920, 1080)
assert len(pitches) == 5, pitches
assert pitches[0]["result"] == "ball" and pitches[1]["result"] == "strike"
assert pitches[2]["result"] == "swinging_strike" and pitches[4]["approx"] is True

summary = summarize_pitching(pitches)
assert summary["pitches"] == 5 and summary["balls"] == 2
assert summary["strikes"] == 3 and summary["swinging_strikes"] == 1 and summary["called_strikes"] == 2

hits = collect_hits(events, 1920, 1080)
assert len(hits) == 2, hits

imgs = {
    "diamond.png": draw_diamond_full(),
    "pitch_chart.png": pitch_chart(pitches),
    "hit_heatmap.png": hit_heatmap(hits),
    "pitching_stats.png": pitching_stats_card(summary),
}
frame = np.full((720, 1280, 3), 40, np.uint8)
eye = BallEye()
for i in range(15):
    frame = eye.overlay(frame, [640 + i * 5 - 10, 360 - 10, 640 + i * 5 + 10, 360 + 10])
imgs["ball_eye.png"] = frame

for name, img in imgs.items():
    p = out / name
    assert cv2.imwrite(str(p), img), name
    assert p.stat().st_size > 5000, (name, p.stat().st_size)
    print("wrote", p, p.stat().st_size, "bytes")
print("baseball viz OK:", len(pitches), "pitches,", len(hits), "hits")
