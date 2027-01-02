"""Detection + tracking layer.

Wraps the E-BARD YOLOv8n model (ball / hoop / player / referee) and ByteTrack.
Supports user seeding: a seeded ball / hoop / team-player / referee box is used to
stabilize identity early in the clip.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO


@dataclass
class FrameDetections:
    frame_idx: int
    players: list  # list of dicts: track_id, box(xyxy), conf
    ball: dict | None  # box, conf, track_id
    hoop: dict | None  # box, conf
    referees: list
    raw: sv.Detections | None = None


def load_seeds(path: str | Path | None) -> dict:
    """Accepts either the flat format (ball/hoop/team_player/ref/calibration)
    or the rich seeder_app.py format ({points: [...], areas: [...]})."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    if "points" in data or "areas" in data:
        for p in data.get("points", []):
            p.setdefault("frame", 0)
        for a in data.get("areas", []):
            a.setdefault("frame", 0)
        flat = {"points": data.get("points", []), "areas": data.get("areas", []), "calibration": {}}
        for pt in data.get("points", []):
            x, y = pt["x"], pt["y"]
            lbl = pt.get("label")
            if lbl == "ball":
                flat["ball"] = [x - 15, y - 15, x + 15, y + 15]
            elif lbl in ("rim", "goal"):
                flat.setdefault("hoop", [x - 25, y - 25, x + 25, y + 25])
            elif lbl == "our_player":
                flat["team_player"] = [x - 20, y - 40, x + 20, y + 40]
            elif lbl == "referee":
                flat["ref"] = [x - 20, y - 40, x + 20, y + 40]
            elif lbl == "court_point" and pt.get("note"):
                flat["calibration"][pt["note"]] = {"xy": [x, y], "frame": pt.get("frame", 0)}
            elif lbl in ("ignore", "bench"):
                # clicked as a point: treat as a default-size zone around the click
                flat.setdefault("areas", []).append(
                    {"label": lbl, "rect": [x - 60, y - 60, x + 60, y + 60],
                     "frame": pt.get("frame", 0)})
        flat["team_names"] = data.get("team_names", {})
        return flat
    return data


class Detector:
    def __init__(self, weights: str, conf: float = 0.35, imgsz: int = 704, ball_weights: str | None = None,
                 class_ids: dict | None = None):
        self.model = YOLO(weights)
        self.ball_model = YOLO(ball_weights) if ball_weights else None
        self.conf = conf
        self.imgsz = imgsz
        self.names = self.model.names
        if class_ids is None:
            # derive from names: E-BARD layout {0: basketball, 1: hoop, 2: player, 3: referee}
            class_ids = {
                "ball": next(c for c, n in self.names.items() if n.lower() == "basketball"),
                "hoop": next(c for c, n in self.names.items() if "hoop" in n.lower()),
                "player": next(c for c, n in self.names.items() if "player" in n.lower()),
                "ref": next(c for c, n in self.names.items() if "ref" in n.lower()),
            }
        self.class_ids = class_ids  # {"ball": id, "hoop": id|None, "player": id, "ref": id}
        thr = max(0.05, min(0.3, conf))
        self.tracker = sv.ByteTrack(track_activation_threshold=thr, minimum_matching_threshold=0.8,
                                    lost_track_buffer=30, frame_rate=30)
        self.ball_tracker = sv.ByteTrack(track_activation_threshold=thr, minimum_matching_threshold=0.8,
                                         lost_track_buffer=30, frame_rate=30)
        self._ball_id: int | None = None

    def detect(self, frame: np.ndarray, frame_idx: int, seeds: dict | None = None,
               ignore_areas: list | None = None, hoop_points: list | None = None) -> FrameDetections:
        results = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        det = sv.Detections.from_ultralytics(results)

        # secondary model (e.g. soccer ball detector): merge its detections as the ball class
        if self.ball_model is not None:
            bres = self.ball_model.predict(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
            bdet = sv.Detections.from_ultralytics(bres)
            if len(bdet):
                bdet.class_id = np.full(len(bdet), self.class_ids["ball"], dtype=int)
                det = sv.Detections.merge([det, bdet])

        if ignore_areas:
            keep = []
            for i, b in enumerate(det.xyxy):
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                inside = any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in ignore_areas)
                if not inside:
                    keep.append(i)
            det = det[keep] if keep else sv.Detections.empty()

        ball_cls = self.class_ids["ball"]
        hoop_cls = self.class_ids.get("hoop")
        player_cls = self.class_ids["player"]
        ref_cls = self.class_ids["ref"]

        players = sv.Detections.empty()
        ball = sv.Detections.empty()
        hoop = sv.Detections.empty()
        refs = sv.Detections.empty()
        for cid, target in ((ball_cls, "ball"), (hoop_cls, "hoop"), (player_cls, "player"), (ref_cls, "ref")):
            mask = det.class_id == cid
            sub = det[mask]
            if target == "ball":
                ball = sub
            elif target == "hoop":
                hoop = sub
            elif target == "player":
                players = sub
            else:
                refs = sub

        # Track players with one ByteTrack instance
        tracked_players = self.tracker.update_with_detections(players) if len(players) else sv.Detections.empty()

        # Ball: dedicated tracker. If a seed point was given, prefer the detection
        # nearest to it while the track is young, then follow by IoU.
        ball_seed_pt = None
        if seeds and "ball" in seeds:
            b = seeds["ball"]
            ball_seed_pt = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
        if len(ball):
            if ball_seed_pt is not None and (self._ball_id is None or not hasattr(self, "_last_ball_box")):
                d = [((bx[0] + bx[2]) / 2 - ball_seed_pt[0]) ** 2 + ((bx[1] + bx[3]) / 2 - ball_seed_pt[1]) ** 2
                     for bx in ball.xyxy]
                chosen = int(np.argmin(d))
            elif hasattr(self, "_last_ball_box"):
                ious = [_iou(bx, self._last_ball_box) for bx in ball.xyxy]
                chosen = int(np.argmax(ious))
            else:
                chosen = int(np.argmax(ball.confidence))
            tracked_ball = self.ball_tracker.update_with_detections(ball[chosen:chosen + 1])
            if len(tracked_ball):
                self._ball_id = int(tracked_ball.tracker_id[0])
        else:
            tracked_ball = self.ball_tracker.update_with_detections(sv.Detections.empty())

        ball_out = None
        if len(tracked_ball):
            i = int(np.argmax(tracked_ball.confidence))
            ball_out = {"box": tracked_ball.xyxy[i].tolist(), "conf": float(tracked_ball.confidence[i]),
                        "track_id": int(tracked_ball.tracker_id[i])}
            self._last_ball_box = tracked_ball.xyxy[i]

        hoop_out = None
        if len(hoop):
            if hoop_points:
                # pick the detected hoop nearest to any (motion-warped) seeded rim point
                def dist_to_nearest_seed(b):
                    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                    return min((cx - sx) ** 2 + (cy - sy) ** 2 for sx, sy in hoop_points)
                dists = [dist_to_nearest_seed(b) for b in hoop.xyxy]
                i = int(np.argmin(dists))
                if dists[i] ** 0.5 > 200:
                    i = int(np.argmax(hoop.confidence))
            else:
                i = int(np.argmax(hoop.confidence))
            hoop_out = {"box": hoop.xyxy[i].tolist(), "conf": float(hoop.confidence[i])}
        elif hoop_points:
            # no hoop detected this frame: fall back to the nearest on-screen warped rim seed
            h, w = frame.shape[:2]
            on_screen = [p for p in hoop_points if 0 <= p[0] <= w and 0 <= p[1] <= h]
            if on_screen:
                sx, sy = on_screen[0]
                hoop_out = {"box": [sx - 25, sy - 25, sx + 25, sy + 25], "conf": 0.0}

        players_out = []
        if len(tracked_players):
            for i in range(len(tracked_players)):
                players_out.append({
                    "track_id": int(tracked_players.tracker_id[i]),
                    "box": tracked_players.xyxy[i].tolist(),
                    "conf": float(tracked_players.confidence[i]),
                })

        refs_out = [{"box": refs.xyxy[i].tolist(), "conf": float(refs.confidence[i])} for i in range(len(refs))]

        return FrameDetections(frame_idx=frame_idx, players=players_out, ball=ball_out,
                               hoop=hoop_out, referees=refs_out, raw=det)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def player_torso_color(frame: np.ndarray, box: list) -> np.ndarray:
    """Mean HSV color of the jersey area (middle band of the player box)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h = y2 - y1
    band = frame[y1 + int(0.25 * h): y1 + int(0.6 * h), x1:x2]
    if band.size == 0:
        return np.array([0.0, 0.0, 0.0])
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    return hsv.reshape(-1, 3).mean(axis=0)
