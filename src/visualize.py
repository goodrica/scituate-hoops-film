"""Visual outputs: annotated video, shot chart, ball heatmap on a court diagram."""
from __future__ import annotations

import cv2
import numpy as np

from .court import draw_court
from .field import draw_field


def _field_img(field: dict | None):
    if field and field.get("type") in ("pitch", "diamond"):
        return draw_field(field["type"], **{k: v for k, v in field.items() if k != "type"})
    return draw_court()


def annotate_frame(frame, det, events_this_frame, teams: dict[int, int]):
    out = frame.copy()
    for p in det.players:
        x1, y1, x2, y2 = [int(v) for v in p["box"]]
        team = teams.get(p["track_id"])
        color = (40, 40, 220) if team == 0 else (220, 120, 40)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, f"#{p['track_id']} T{team}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    if det.ball:
        x1, y1, x2, y2 = [int(v) for v in det.ball["box"]]
        cv2.circle(out, (int((x1 + x2) / 2), int((y1 + y2) / 2)), 6, (0, 200, 255), -1)
    if det.hoop:
        x1, y1, x2, y2 = [int(v) for v in det.hoop["box"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for e in events_this_frame:
        cv2.putText(out, e.type.upper(), (20, 30 + 20 * len(events_this_frame)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return out


def shot_chart(stats: dict, field: dict | None = None, px_per_unit: float = 12.0) -> np.ndarray:
    """Field diagram with shot locations: green circle = make, red X = miss."""
    img = _field_img(field)
    scale = img.shape[1] / (field.get("length_m", field.get("width_ft", 94.0)) if field else 94.0)
    for sh in stats["shots"]:
        if not sh.get("court_xy"):
            continue
        x, y = sh["court_xy"]
        pt = (int(x * scale), int(y * scale))
        r = sh["result"]
        if r in ("make", "goal"):
            cv2.circle(img, pt, 10, (0, 160, 0), 3)
            cv2.circle(img, pt, 4, (0, 200, 0), -1)
        elif r == "on_target":
            cv2.circle(img, pt, 9, (220, 160, 0), 3)
        elif r in ("miss", "off_target"):
            cv2.line(img, (pt[0] - 8, pt[1] - 8), (pt[0] + 8, pt[1] + 8), (0, 0, 220), 3)
            cv2.line(img, (pt[0] - 8, pt[1] + 8), (pt[0] + 8, pt[1] - 8), (0, 0, 220), 3)
        elif r == "blocked":
            cv2.line(img, (pt[0] - 8, pt[1] - 8), (pt[0] + 8, pt[1] + 8), (255, 0, 255), 3)
            cv2.line(img, (pt[0] - 8, pt[1] + 8), (pt[0] + 8, pt[1] - 8), (255, 0, 255), 3)
        else:  # attempt with unresolved outcome
            cv2.circle(img, pt, 8, (60, 60, 60), 2)
    # legend
    lx, ly = 10, 14
    cv2.circle(img, (lx + 6, ly), 6, (0, 160, 0), 2); cv2.putText(img, "make/goal", (lx + 18, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,30,30), 1)
    cv2.line(img, (lx + 82, ly - 5), (lx + 92, ly + 5), (0, 0, 220), 2); cv2.line(img, (lx + 82, ly + 5), (lx + 92, ly - 5), (0, 0, 220), 2)
    cv2.putText(img, "miss", (lx + 98, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,30,30), 1)
    cv2.circle(img, (lx + 136, ly), 6, (220, 160, 0), 2); cv2.putText(img, "on target", (lx + 148, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,30,30), 1)
    cv2.circle(img, (lx + 216, ly), 6, (60, 60, 60), 2); cv2.putText(img, "attempt", (lx + 228, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,30,30), 1)
    cv2.line(img, (lx + 286, ly - 5), (lx + 296, ly + 5), (255, 0, 255), 2); cv2.line(img, (lx + 286, ly + 5), (lx + 296, ly - 5), (255, 0, 255), 2)
    cv2.putText(img, "block", (lx + 302, ly + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30,30,30), 1)
    return img


def heatmap(ball_court_pts: list, field: dict | None = None) -> np.ndarray:
    court = _field_img(field)
    h, w = court.shape[:2]
    unit_w = field.get("length_m", field.get("width_ft", 94.0)) if field else 94.0
    unit_h = field.get("width_m", field.get("height_ft", 50.0)) if field else 50.0
    sx, sy = w / unit_w, h / unit_h
    acc = np.zeros((h, w), np.float32)
    for x, y in ball_court_pts:
        if 0 <= x <= unit_w and 0 <= y <= unit_h:
            acc[int(y * sy), int(x * sx)] += 1.0
    if acc.max() > 0:
        acc = acc / acc.max()
    acc = cv2.GaussianBlur(acc, (0, 0), min(sx, sy) * 1.5)
    if acc.max() > 0:
        acc = acc / acc.max()
    heat = cv2.applyColorMap((acc * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(court, 0.45, heat, 0.55, 0)
    return out
