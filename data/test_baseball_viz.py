"""Render all baseball graphics with synthetic data and verify the PNGs land.
Run: python data/test_baseball_viz.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.baseball_viz import (BallEye, attach_mph, collect_hits, collect_pitches,
                              draw_diamond_full, estimate_mph, hit_heatmap, pitch_chart,
                              pitch_flights, pitching_stats_card, summarize_pitching)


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

# mph estimation: 60.5 ft in 14 frames at 30 fps ~= 90 mph; 20 frames ~= 62 mph
assert abs(estimate_mph(60.5, 14, 30.0) - 88.4) < 0.5
assert abs(estimate_mph(60.5, 20, 30.0) - 61.9) < 0.5
ball_history = [(f, 100.0 + f * 40, 400.0) for f in range(0, 15)] + \
               [(f, 100.0 + (f - 30) * 40, 400.0) for f in range(30, 50)]
flights = pitch_flights(ball_history)
assert len(flights) == 2 and flights[0]["frames"] == 14 and flights[1]["frames"] == 19
p2 = [dict(p) for p in pitches]
p2[0]["frame"] = 14
p2[1]["frame"] = 49
attach_mph(p2, flights, 30.0)
assert 85 < p2[0]["mph"] < 95 and 60 < p2[1]["mph"] < 68, p2
s2 = summarize_pitching(p2)
assert s2["avg_mph"] > 0 and s2["max_mph"] >= s2["avg_mph"]
pitches = attach_mph(pitches, flights, 30.0)
summary = summarize_pitching(pitches)
assert summary["avg_mph"] > 0 and summary["max_mph"] >= summary["avg_mph"]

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
