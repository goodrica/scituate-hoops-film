"""Interactive seeding UI.

Run once per video on its first frame. Click, in any order:
  b  -> click the BASKETBALL (then press b again is not needed; one click per item)
  h  -> click the HOOP
  t  -> click ONE player of YOUR team
  r  -> click the REFEREE
  c  -> click COURT calibration points (pick a landmark, then click it on screen;
        press the landmark key first: 1..9,0 map to the list shown; at least 4)
  s  -> SAVE seeds to JSON and quit
  q  -> quit without saving

Usage: python -m src.seed_ui --video data/clip.mp4 --out configs/seeds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .court import COURT_LANDMARKS

LANDMARK_KEYS = "1234567890abcdefghij"


def run(video: str, out: str):
    cap = cv2.VideoCapture(video)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"cannot read first frame of {video}")
    disp = frame.copy()
    seeds: dict = {"calibration": {}}
    pending = None  # what the next click means
    clicks: list[tuple[int, int]] = []

    def redraw():
        d = disp.copy()
        for k, v in seeds.items():
            if k == "calibration":
                for lid, p in v.items():
                    cv2.circle(d, (int(p[0]), int(p[1])), 8, (255, 0, 255), -1)
                    cv2.putText(d, lid, (int(p[0]) + 10, int(p[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
            elif isinstance(v, list):
                x1, y1, x2, y2 = v
                cv2.rectangle(d, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
                cv2.putText(d, k, (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(d, f"next click: {pending or 'press b/h/t/r/c'}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("seed", d)

    def on_click(event, x, y, flags, param):
        nonlocal pending
        if event != cv2.EVENT_LBUTTONDOWN or pending is None:
            return
        if pending in ("ball", "hoop", "team_player", "ref"):
            # draw a box around a ~40px region centered on click
            seeds[pending] = [x - 20, y - 20, x + 20, y + 20]
            pending = None
        elif pending.startswith("court:"):
            lid = pending.split(":", 1)[1]
            seeds["calibration"][lid] = [x, y]
            pending = None
        redraw()

    cv2.namedWindow("seed")
    cv2.setMouseCallback("seed", on_click)
    print("Keys: b=ball h=hoop t=your-team-player r=ref | court: c then landmark key | s=save q=quit")
    print("Court landmarks:")
    for i, lid in enumerate(COURT_LANDMARKS):
        print(f"  {LANDMARK_KEYS[i]} = {lid} {COURT_LANDMARKS[lid]}")
    redraw()
    while True:
        key = cv2.waitKey(0) & 0xFF
        if key == ord("b"):
            pending = "ball"
        elif key == ord("h"):
            pending = "hoop"
        elif key == ord("t"):
            pending = "team_player"
        elif key == ord("r"):
            pending = "ref"
        elif key == ord("c"):
            pending = "court-pick"
        elif pending == "court-pick" and chr(key) in LANDMARK_KEYS:
            idx = LANDMARK_KEYS.index(chr(key))
            if idx < len(COURT_LANDMARKS):
                pending = f"court:{list(COURT_LANDMARKS)[idx]}"
        elif key == ord("s"):
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_text(json.dumps(seeds, indent=2))
            print(f"saved -> {out}")
            break
        elif key == ord("q"):
            break
        redraw()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="configs/seeds.json")
    a = ap.parse_args()
    run(a.video, a.out)
