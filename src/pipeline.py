"""Main pipeline: video -> detections -> events -> stats + visuals.

Two passes:
  pass 1: camera-motion only (fast) -> per-frame homography history
  pass 2: detection/tracking/events, with every seed warped from the frame it was
          clicked on to the current frame (seeds may come from different frames).

Usage:
  python -m src.pipeline --video data/clip.mp4 [--seeds data/clip.seeds.json] [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .court import CourtMapper
from .detection import Detector, load_seeds, player_torso_color
from .events import Event, EventDetector
from .field import FieldMapper
from .motion import CameraMotion
from .soccer_events import SoccerEventDetector
from .stats import compute_stats, compute_soccer_stats, write_outputs, write_soccer_outputs
from .teams import classify_teams
from .visualize import annotate_frame, heatmap, shot_chart


def _pass_motion(video: str) -> CameraMotion:
    motion = CameraMotion()
    cap = cv2.VideoCapture(video)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        motion.update(frame)
    cap.release()
    return motion


def run(video: str, config_path: str, seeds_path: str | None, stride_override: int | None = None,
        out_override: str | None = None, sport: str = "basketball"):
    cfg = yaml.safe_load(Path(config_path).read_text())
    sport_cfg_path = Path(__file__).parent.parent / "configs" / "sports" / f"{sport}.yaml"
    sport_cfg = yaml.safe_load(sport_cfg_path.read_text()) if sport_cfg_path.exists() else {}
    if sport_cfg.get("model"):
        cfg["model"].update({k: v for k, v in sport_cfg["model"].items() if k in ("weights", "conf_threshold", "imgsz")})
        cfg["model"]["ball_weights"] = sport_cfg["model"].get("ball_weights")
        cfg["model"]["class_ids"] = sport_cfg["model"].get("class_ids")
    if sport_cfg.get("field"):
        cfg["field"] = sport_cfg["field"]
    seeds = load_seeds(seeds_path)
    out_dir = Path(out_override or cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    team_names = seeds.get("team_names", {})

    print("pass 1/2: camera motion ...")
    motion = _pass_motion(video)
    print(f"  motion locked on {motion.locked}/{motion.frames} frames")

    # --- court calibration: normalize court seeds (any frame) to frame 0 ---
    field = cfg.get("field", {"type": "court", "width_ft": cfg["court"]["width_ft"],
                               "height_ft": cfg["court"]["height_ft"]})
    if sport == "soccer":
        mapper = FieldMapper(field.get("length_m", 105.0), field.get("width_m", 68.0))
    else:
        mapper = CourtMapper(cfg["court"]["width_ft"], cfg["court"]["height_ft"])
    calib = seeds.get("calibration", {})
    if isinstance(next(iter(calib.values()), None), dict):
        cal_pts = {k: v["xy"] for k, v in calib.items()}
        cal_frames = {k: v.get("frame", 0) for k, v in calib.items()}
    else:
        cal_pts = calib
        cal_frames = {k: 0 for k in calib}
    if len(cal_pts) >= 4:
        cal0 = {}
        for k, xy in cal_pts.items():
            cal0[k] = list(motion.warp_between((xy[0], xy[1]), cal_frames[k], 0))
        mapper.calibrate(cal0)
        print(f"court calibrated with {len(cal_pts)} points (normalized to frame 0)")
    elif cal_pts:
        print(f"only {len(cal_pts)} court point(s) seeded - need 4+ for heatmap/shot chart; continuing without court map")

    # --- seed collections with their source frames ---
    ignore_seeds = [(a["rect"], a.get("frame", 0)) for a in seeds.get("areas", []) if a.get("label") == "ignore"]
    rim_seeds = [((p["x"], p["y"]), p.get("frame", 0)) for p in seeds.get("points", [])
                 if p.get("label") in ("rim", "goal")]
    team_seed = next((((p["x"], p["y"]), p.get("frame", 0)) for p in seeds.get("points", [])
                      if p.get("label") == "our_player"), None)
    ball_seed = next((p for p in seeds.get("points", []) if p.get("label") == "ball"), None)
    if ball_seed is not None:
        seeds = dict(seeds)
        seeds["ball"] = [ball_seed["x"] - 15, ball_seed["y"] - 15,
                         ball_seed["x"] + 15, ball_seed["y"] + 15]

    det = Detector(cfg["model"]["weights"], cfg["model"]["conf_threshold"], cfg["model"]["imgsz"],
                   ball_weights=cfg["model"].get("ball_weights"), class_ids=cfg["model"].get("class_ids"))
    if sport == "soccer":
        ev = SoccerEventDetector(cfg["possession"]["hold_distance_px"], cfg["possession"]["loose_buffer"],
                                 cfg["events"]["shot_distance_px"], cfg["events"]["min_release_speed"],
                                 length_m=field.get("length_m", 105.0), width_m=field.get("width_m", 68.0))
    else:
        ev = EventDetector(cfg["possession"]["hold_distance_px"], cfg["possession"]["loose_buffer"],
                           cfg["events"]["shot_distance_px"], cfg["events"]["min_release_speed"])

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = stride_override or int(cfg["processing"]["frame_stride"])

    vw = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)) \
        if cfg["output"]["annotated_video"] else None

    print("pass 2/2: detection + events ...")
    frame_idx = 0
    color_buffer: dict[int, list] = {}
    teams: dict[int, int] = {}
    ball_court_pts: list[tuple[float, float]] = []
    player_tracks: dict[int, list] = {}
    all_events = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi = min(frame_idx, len(motion.history) - 1)
        if frame_idx % stride == 0:
            w_ignore = [motion.warp_rect_between(r, f, fi) for r, f in ignore_seeds]
            w_rims = [motion.warp_between(pt, f, fi) for pt, f in rim_seeds]
            w_team = motion.warp_between(team_seed[0], team_seed[1], fi) if team_seed else None
            d = det.detect(frame, frame_idx, seeds, w_ignore, w_rims)
            for p in d.players:
                color_buffer.setdefault(p["track_id"], []).append(player_torso_color(frame, p["box"]))
                if len(color_buffer[p["track_id"]]) > 10:
                    color_buffer[p["track_id"]] = color_buffer[p["track_id"]][-10:]
            if frame_idx % (15 * stride) == 0 and len(color_buffer) >= 2:
                mean_colors = {tid: sum(cs) / len(cs) for tid, cs in color_buffer.items()}
                seed_tid = None
                if w_team is not None:
                    best, best_d = None, 1e18
                    for p in d.players:
                        x1, y1, x2, y2 = p["box"]
                        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                        dist = (cx - w_team[0]) ** 2 + (cy - w_team[1]) ** 2
                        if dist < best_d:
                            best, best_d = p["track_id"], dist
                    seed_tid = best
                teams = classify_teams(mean_colors, seed_tid)
            new_events = ev.update(frame_idx, d.players, d.ball, d.hoop, teams, mapper)
            ev.tick_airborne()
            all_events.extend(new_events)
            if d.ball and mapper.H is not None:
                x1, y1, x2, y2 = d.ball["box"]
                c = mapper.to_court(((x1 + x2) / 2, (y1 + y2) / 2))
                if c and mapper.on_court(c):
                    ball_court_pts.append(c)
            if mapper.H is not None:
                for p in d.players:
                    x1, y1, x2, y2 = p["box"]
                    c = mapper.to_court(((x1 + x2) / 2, (y1 + y2) / 2))
                    if c and mapper.on_court(c):
                        player_tracks.setdefault(p["track_id"], []).append((frame_idx, c[0], c[1]))
            if vw:
                vw.write(annotate_frame(frame, d, new_events, teams))
            if new_events:
                names = [f"{e.type}({team_names.get(str(e.team), f'T{e.team}')})" for e in new_events]
                print(f"[{frame_idx}] " + ", ".join(names))
        frame_idx += 1
    cap.release()
    if vw:
        vw.release()

    # merge human-tagged events from the seeder (steal / traveling / double_dribble / ...)
    fps_h = fps
    for tag in seeds.get("events", []):
        all_events.append(Event(tag.get("type", "tag"), int(tag.get("frame", 0)),
                                team=tag.get("team"), detail="human",
                                px=None))
    ev.finalize()
    if sport == "soccer":
        stats = compute_soccer_stats(all_events, possessions=ev.possessions,
                                     player_tracks=player_tracks, teams=teams, fps=fps,
                                     length_m=field.get("length_m", 105.0))
    else:
        stats = compute_stats(all_events, cfg["court"]["three_pt_radius_ft"],
                              possessions=ev.possessions, player_tracks=player_tracks,
                              teams=teams, fps=fps)
    stats["video"] = video
    # approximate court position for shots when the court isn't calibrated:
    # map the release pixel proportionally onto the court (marked as approx)
    dim_x = field.get("length_m", cfg["court"]["width_ft"])
    dim_y = field.get("width_m", cfg["court"]["height_ft"])
    for sh in stats["shots"]:
        if not sh.get("court_xy") and sh.get("px"):
            fx, fy = sh["px"]
            sh["court_xy"] = (fx / width * dim_x, fy / height * dim_y)
            sh["approx"] = True
    if team_names:
        stats["teams"] = {team_names.get(str(t), str(t)): s for t, s in stats["teams"].items()}
        for sh in stats["shots"]:
            if sh.get("team") is not None:
                sh["team"] = team_names.get(str(sh["team"]), sh["team"])
        if "players" in stats:
            for p in stats["players"].values():
                if p.get("team") is not None:
                    p["team"] = team_names.get(str(p["team"]), p["team"])
    if sport == "soccer":
        write_soccer_outputs(stats, all_events, out_dir)
    else:
        write_outputs(stats, all_events, out_dir)
    if cfg["output"]["shot_chart"]:
        cv2.imwrite(str(out_dir / "shot_chart.png"), shot_chart(stats, field=field))
    if cfg["output"]["heatmap"]:
        cv2.imwrite(str(out_dir / "heatmap.png"), heatmap(ball_court_pts, field=field))
    print(json.dumps(stats["teams"], indent=2))
    print(f"outputs -> {out_dir} (events: {len(all_events)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--stride", type=int, default=None, help="process every Nth frame")
    ap.add_argument("--out", default=None, help="output directory override")
    ap.add_argument("--sport", default="basketball", choices=["basketball", "soccer", "baseball"])
    a = ap.parse_args()
    run(a.video, a.config, a.seeds, a.stride, a.out, a.sport)
