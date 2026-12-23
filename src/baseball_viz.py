"""Baseball-specific graphics: diamond field, hit heatmap over time, estimated
pitch-location chart (ball / called strike / swinging strike), pitching stats
card, and a "ball eye" tracking inset for the annotated video.

Pitch locations are ESTIMATED: from seeded plate/mound calibration when available,
otherwise mapped proportionally from ball pixel position (flagged approx).
Zone coordinates are in feet relative to home plate center: x = horizontal
(- = catcher's left / outside to RH batter), y = height above ground.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

# MLB strike zone (approx): 17in wide, knee-to-mid-chest ~ 1.5ft..3.5ft
ZONE = {"x0": -17 / 24.0, "x1": 17 / 24.0, "y0": 1.5, "y1": 3.5}

PITCH_COLORS = {  # BGR
    "ball": (255, 120, 0),          # outside the zone
    "strike": (0, 0, 220),          # called strike, down the middle
    "swinging_strike": (0, 140, 255),
    "foul": (0, 200, 200),
    "in_play": (0, 180, 0),
}

MOUND_TO_PLATE_FT = 60.5  # MLB distance from rubber to back of home plate
FT_PER_S_TO_MPH = 0.681818


def estimate_mph(distance_ft: float, frames: float, fps: float) -> float:
    """Estimated pitch speed: distance over time. 60.5 ft mound-to-plate divided
    by flight time (release -> plate crossing)."""
    if frames <= 0 or fps <= 0:
        return 0.0
    return distance_ft / (frames / fps) * FT_PER_S_TO_MPH


def pitch_flights(ball_history: list, gap: int = 5) -> list:
    """Segment the ball track into pitch flights. ball_history: [(frame, cx, cy), ...].
    A gap of > `gap` undetected frames starts a new pitch. Each flight returns
    {release_frame, plate_frame, frames, mph} using mound-to-plate distance."""
    flights = []
    cur = []
    for rec in ball_history:
        if cur and rec[0] - cur[-1][0] > gap:
            flights.append(cur)
            cur = []
        cur.append(rec)
    if cur:
        flights.append(cur)
    out = []
    for fl in flights:
        if len(fl) < 2:
            continue
        release, plate = fl[0][0], fl[-1][0]
        out.append({"release_frame": release, "plate_frame": plate,
                    "frames": plate - release, "mph": estimate_mph(MOUND_TO_PLATE_FT, plate - release, 30.0)})
    return out


def attach_mph(pitches: list, flights: list, fps: float = 30.0) -> list:
    """Attach an estimated mph to each pitch record by matching the pitch event frame
    to the flight whose plate crossing is nearest (recompute mph at the real fps)."""
    for p in pitches:
        best = None
        for fl in flights:
            fl["mph"] = estimate_mph(MOUND_TO_PLATE_FT, fl["frames"], fps)
            d = abs(fl["plate_frame"] - p.get("frame", -1))
            if best is None or d < best[0]:
                best = (d, fl)
        if best is not None:
            p["mph"] = round(best[1]["mph"], 1)
    return pitches


def draw_diamond_full(base_path_ft: float = 90.0, px_per_ft: float = 6.0) -> np.ndarray:
    """Top-down baseball field (BGR): grass, dirt infield, foul lines, bases,
    mound, home plate, batter's boxes, outfield arc."""
    size = int(3.2 * base_path_ft * px_per_ft)
    img = np.full((size, size, 3), (60, 140, 60), np.uint8)  # grass green (BGR)
    c = size // 2
    dirt = (150, 190, 220)  # light brown-blue dirt in BGR
    line = (240, 240, 240)

    def B(dist_ft: float, angle_deg: float):
        a = math.radians(angle_deg)
        return int(c + dist_ft * px_per_ft * math.cos(a)), int(c - dist_ft * px_per_ft * math.sin(a))

    home = B(0, 90)
    first = B(base_path_ft, 45)
    second = B(base_path_ft * math.sqrt(2), 90)
    third = B(base_path_ft, 135)
    mound = B(base_path_ft * 0.66, 90)

    # dirt infield (diamond + mound area)
    diamond = np.array([home, first, second, third], np.int32)
    cv2.fillPoly(img, [diamond], dirt)
    cv2.circle(img, mound, int(12 * px_per_ft), dirt, -1)
    cv2.circle(img, home, int(14 * px_per_ft), dirt, -1)

    # foul lines from home through 1st/3rd extended to the outfield arc
    fence_r = int(1.55 * base_path_ft * px_per_ft)
    cv2.line(img, home, B(fence_r / px_per_ft, 45), line, 2)
    cv2.line(img, home, B(fence_r / px_per_ft, 135), line, 2)
    cv2.ellipse(img, home, (fence_r, fence_r), 0, 45, 135, line, 2)

    # base paths
    for a, b in ((home, first), (first, second), (second, third), (third, home)):
        cv2.line(img, a, b, (200, 200, 200), 2)
    # bases
    for b in (first, second, third):
        cv2.circle(img, b, int(2.5 * px_per_ft), (255, 255, 255), -1)
        cv2.circle(img, b, int(2.5 * px_per_ft), line, 1)
    # home plate (pentagon-ish)
    cv2.circle(img, home, int(2.5 * px_per_ft), (255, 255, 255), -1)
    # pitcher's mound + rubber
    cv2.circle(img, mound, int(9 * px_per_ft), (170, 205, 235), -1)
    cv2.circle(img, mound, int(9 * px_per_ft), line, 2)
    cv2.rectangle(img, (mound[0] - 1, mound[1] - int(0.5 * px_per_ft)),
                  (mound[0] + 1, mound[1] + int(0.5 * px_per_ft)), (255, 255, 255), -1)
    # batter's boxes either side of home
    bw = int(3 * px_per_ft)
    for s in (-1, 1):
        x0 = home[0] + s * int(1.2 * px_per_ft) - (bw if s < 0 else 0)
        cv2.rectangle(img, (x0, home[1] - bw), (x0 + bw, home[1] + bw), line, 1)
    cv2.putText(img, "2B", (second[0] - 8, second[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, line, 1)
    cv2.putText(img, "LF", (int(c - 0.62 * fence_r) - 20, int(c - 0.62 * fence_r)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, line, 2)
    cv2.putText(img, "CF", (c - 8, int(c - 0.92 * fence_r)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, line, 2)
    cv2.putText(img, "RF", (int(c + 0.62 * fence_r) - 20, int(c - 0.62 * fence_r)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, line, 2)
    return img


def _diamond_to_px(pt, img, base_path_ft=90.0, px_per_ft=6.0):
    """Field coords -> px. Origin at 2B, x_ft toward 1B (screen right), y_ft toward home
    (screen down); home sits at the bottom vertex of the diamond."""
    c = img.shape[1] // 2
    top_y = c - int(base_path_ft * math.sqrt(2) * px_per_ft)  # 2B screen y
    return int(c + pt[0] * px_per_ft), int(top_y + pt[1] * px_per_ft)


def hit_heatmap(hit_pts: list, base_path_ft: float = 90.0) -> np.ndarray:
    """Diamond with hit locations over time: early hits blue -> late hits red,
    plus a density glow. hit_pts: list of (x_ft, y_ft) in field coords (origin 2B)."""
    img = draw_diamond_full(base_path_ft)
    if not hit_pts:
        return img
    acc = np.zeros(img.shape[:2], np.float32)
    px = [_diamond_to_px(p, img, base_path_ft) for p in hit_pts if p]
    for p in px:
        if 0 <= p[1] < img.shape[0] and 0 <= p[0] < img.shape[1]:
            acc[p[1], p[0]] += 1.0
    if acc.max() > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), 8)
        acc = acc / acc.max()
    heat = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
    n = len(px)
    for i, p in enumerate(px):  # time order: blue -> red
        t = i / max(1, n - 1)
        color = (int(255 * (1 - t)), 0, int(255 * t))
        cv2.circle(img, p, 8, color, -1)
        cv2.circle(img, p, 8, (255, 255, 255), 2)
    cv2.putText(img, "hit heatmap (blue=early, red=late)", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


def pitch_chart(pitches: list) -> np.ndarray:
    """Catcher's-eye pitch chart. pitches: list of dicts {x, y (zone ft), result}.
    result in ball / strike / swinging_strike / foul / in_play. Estimated locations."""
    W, H = 480, 560
    img = np.full((H, W, 3), (245, 245, 245), np.uint8)
    line = (30, 30, 30)
    # chart bounds in zone feet
    x0, x1, y0, y1 = -2.0, 2.0, 0.0, 5.0

    def P(x, y):
        return int((x - x0) / (x1 - x0) * W), int(H - (y - y0) / (y1 - y0) * H)

    # strike zone
    zx0, zy0 = P(ZONE["x0"], ZONE["y0"])
    zx1, zy1 = P(ZONE["x1"], ZONE["y1"])
    cv2.rectangle(img, (zx0, zy1), (zx1, zy0), (220, 220, 220), -1)
    cv2.rectangle(img, (zx0, zy1), (zx1, zy0), line, 2)
    # middle thirds
    for fx in (-1 / 3, 1 / 3):
        a = P(ZONE["x0"] + fx * (ZONE["x1"] - ZONE["x0"]), 0)
        cv2.line(img, (a[0], zy0), (a[0], zy1), (200, 200, 200), 1)
    for fy in (1 / 3, 2 / 3):
        a = P(0, ZONE["y0"] + fy * (ZONE["y1"] - ZONE["y0"]))
        cv2.line(img, (zx0, a[1]), (zx1, a[1]), (200, 200, 200), 1)
    # home plate marker at bottom center
    cv2.putText(img, "HOME", (P(0, 0.15)[0] - 18, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, line, 1)
    for p in pitches:
        result = p.get("result", "ball")
        color = PITCH_COLORS.get(result, (120, 120, 120))
        pt = P(p.get("x", 0.0), p.get("y", 2.5))
        cv2.circle(img, pt, 7, color, -1)
        cv2.circle(img, pt, 7, line, 1)
        if p.get("mph"):
            cv2.putText(img, f"{p['mph']:.0f}", (pt[0] + 9, pt[1] + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, line, 1)
    # legend
    lx, ly = 12, 24
    for label, key in (("ball (outside)", "ball"), ("strike (down middle)", "strike"),
                       ("swinging strike", "swinging_strike"), ("foul", "foul"), ("in play", "in_play")):
        cv2.circle(img, (lx + 6, ly), 6, PITCH_COLORS[key], -1)
        cv2.putText(img, label, (lx + 18, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, line, 1)
        ly += 22
    cv2.putText(img, "estimated pitch locations (catcher's eye)", (10, H - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, line, 1)
    return img


def pitching_stats_card(pitching: dict) -> np.ndarray:
    """Pitching stats panel image. pitching: dict of counts (pitches, strikes, ...)."""
    rows = [
        ("Pitches", pitching.get("pitches", 0)),
        ("Strikes", pitching.get("strikes", 0)),
        ("Balls", pitching.get("balls", 0)),
        ("Swinging strikes", pitching.get("swinging_strikes", 0)),
        ("Called strikes", pitching.get("called_strikes", 0)),
        ("Strike%", f"{100 * pitching.get('strikes', 0) / max(1, pitching.get('pitches', 0)):.0f}%"),
        ("Avg mph (est)", pitching.get("avg_mph", 0.0)),
        ("Max mph (est)", pitching.get("max_mph", 0.0)),
        ("K (3 strikes)", pitching.get("k", 0)),
        ("BB (4 balls)", pitching.get("bb", 0)),
        ("Hits allowed", pitching.get("hits_allowed", 0)),
        ("HR allowed", pitching.get("hr_allowed", 0)),
    ]
    W, H = 360, 40 + 26 * len(rows)
    img = np.full((H, W, 3), (250, 250, 250), np.uint8)
    cv2.putText(img, "PITCHING", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)
    y = 48
    for label, val in rows:
        cv2.putText(img, label, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1)
        cv2.putText(img, str(val), (W - 90, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 200), 2)
        y += 26
    return img


def collect_pitches(events: list, width: int = 1920, height: int = 1080) -> list:
    """Extract pitch records from events. Event types strike/ball/swinging_strike/
    pitch/foul; detail may be a dict {x, y, result} (zone ft) or 'human' with px
    (pixel position, mapped proportionally onto the zone window and flagged approx)."""
    out = []
    for e in events:
        t = getattr(e, "type", "")
        if t not in ("pitch", "strike", "ball", "swinging_strike", "foul"):
            continue
        detail = getattr(e, "detail", None)
        px = getattr(e, "px", None)
        if isinstance(detail, dict):
            rec = {"x": detail.get("x", 0.0), "y": detail.get("y", 2.5),
                   "result": detail.get("result", t), "frame": e.frame, "approx": detail.get("approx", False)}
        elif px is not None:
            rec = {"x": -2.0 + 4.0 * px[0] / max(1, width), "y": 5.0 * px[1] / max(1, height),
                   "result": t if t != "pitch" else "strike",
                   "frame": e.frame, "approx": True}
        else:
            continue
        out.append(rec)
    return out


def collect_hits(events: list, width: int, height: int) -> list:
    """Hit locations in field coords (origin 2B, x toward 1B/3B, y toward home, ft)."""
    pts = []
    for e in events:
        if getattr(e, "type", "") not in ("hit", "home_run"):
            continue
        detail = getattr(e, "detail", None)
        if isinstance(detail, dict) and "fx" in detail:
            pts.append((detail["fx"], detail["fy"]))
        elif getattr(e, "px", None):
            fx, fy = e.px
            pts.append(((fx / max(1, width) - 0.5) * 200.0, (0.5 - fy / max(1, height)) * 200.0))
    return pts


def summarize_pitching(pitches: list) -> dict:
    s = {"pitches": len(pitches)}
    for key in ("strikes", "balls", "swinging_strikes", "called_strikes"):
        s[key] = 0
    for p in pitches:
        r = p.get("result")
        if r == "ball":
            s["balls"] += 1
        elif r == "swinging_strike":
            s["swinging_strikes"] += 1
            s["strikes"] += 1
        elif r == "strike":
            s["called_strikes"] += 1
            s["strikes"] += 1
    s["k"] = s["bb"] = s["hits_allowed"] = s["hr_allowed"] = 0  # needs AB context; tags fill these
    speeds = [p["mph"] for p in pitches if p.get("mph")]
    s["avg_mph"] = round(sum(speeds) / len(speeds), 1) if speeds else 0.0
    s["max_mph"] = round(max(speeds), 1) if speeds else 0.0
    return s


class BallEye:
    """'Eye for the ball': zoomed crop that follows the detected ball, with a
    short trail — overlaid on the annotated frame."""

    def __init__(self, crop_half: int = 48, scale: int = 4, trail: int = 12):
        self.crop_half = crop_half
        self.scale = scale
        self.trail = deque(maxlen=trail)

    def overlay(self, frame: np.ndarray, ball_box: list | None) -> np.ndarray:
        out = frame.copy()
        h, w = frame.shape[:2]
        if ball_box is not None:
            x1, y1, x2, y2 = [int(v) for v in ball_box]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            self.trail.append((cx, cy))
            ch = self.crop_half
            crop = frame[max(0, cy - ch):cy + ch, max(0, cx - ch):cx + ch]
            if crop.size:
                eye = cv2.resize(crop, (ch * 2 * self.scale, ch * 2 * self.scale), interpolation=cv2.INTER_NEAREST)
                eh, ew = eye.shape[:2]
                ox, oy = w - ew - 12, 12
                out[oy:oy + eh, ox:ox + ew] = eye
                cv2.rectangle(out, (ox, oy), (ox + ew, oy + eh), (0, 140, 255), 2)
                cv2.line(out, (ox + ew // 2, oy), (ox + ew // 2, oy + eh), (0, 140, 255), 1)
                cv2.line(out, (ox, oy + eh // 2), (ox + ew, oy + eh // 2), (0, 140, 255), 1)
                cv2.putText(out, "BALL EYE", (ox + 6, oy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)
        for i, (tx, ty) in enumerate(self.trail):
            a = (i + 1) / len(self.trail)
            cv2.circle(out, (tx, ty), 3, (0, int(255 * (1 - a)), int(255 * a)), -1)
        return out
