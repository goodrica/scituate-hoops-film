"""Sport field diagrams: basketball court, soccer pitch, baseball diamond.
Coordinates: basketball in feet (94x50), soccer in meters (105x68), baseball in feet (diamond).
"""
from __future__ import annotations

import cv2
import numpy as np

from .court import draw_court


def draw_pitch(length_m: float = 105.0, width_m: float = 68.0, px_per_m: float = 10.0) -> np.ndarray:
    """Top-down soccer pitch (BGR). FIFA standard 105x68 m."""
    w, h = int(length_m * px_per_m), int(width_m * px_per_m)
    img = np.full((h, w, 3), 245, np.uint8)
    line = (30, 30, 30)
    lw = 2

    def P(x, y):
        return int(round(x * px_per_m)), int(round(y * px_per_m))

    mid_x, mid_y = length_m / 2, width_m / 2
    # Boundary, halfway line, center circle + spot
    cv2.rectangle(img, P(0, 0), P(length_m, width_m), line, lw)
    cv2.line(img, P(mid_x, 0), P(mid_x, width_m), line, lw)
    cv2.circle(img, P(mid_x, mid_y), int(9.15 * px_per_m), line, lw)
    cv2.circle(img, P(mid_x, mid_y), 2, line, -1)
    for gx in (0.0, length_m):
        left = gx == 0.0
        # Goal box: 40.32m x 18.32m (centered on goal), penalty box: 40.32 x 40.32... use 16.5m/40.3m
        cv2.rectangle(img, P(gx if left else gx - 16.5, mid_y - 20.16),
                      P(gx + 16.5 if left else gx, mid_y + 20.16), line, lw)          # penalty area
        cv2.rectangle(img, P(gx if left else gx - 5.5, mid_y - 9.16),
                      P(gx + 5.5 if left else gx, mid_y + 9.16), line, lw)               # goal area
        # Penalty spot + arc
        px_ = 11.0 if left else length_m - 11.0
        cv2.circle(img, P(px_, mid_y), 2, line, -1)
        cv2.ellipse(img, P(px_, mid_y), (int(9.15 * px_per_m), int(9.15 * px_per_m)), 0,
                    270 if left else 90, 90 if left else 270, line, lw)
        # Goal (7.32m wide)
        cv2.line(img, P(gx, mid_y - 3.66), P(gx, mid_y + 3.66), (0, 0, 200), 4)
        # Corner arcs
        for cy in (0.0, width_m):
            cv2.ellipse(img, P(gx, cy), (int(1 * px_per_m), int(1 * px_per_m)), 0,
                        (0 if left else 90) if cy == 0 else (180 if left else 270),
                        (90 if left else 180) if cy == 0 else (270 if left else 360), line, lw)
    return img


def draw_diamond(base_path_ft: float = 90.0, px_per_ft: float = 9.0) -> np.ndarray:
    """Top-down baseball diamond (BGR)."""
    size = int(2.2 * base_path_ft * px_per_ft)
    img = np.full((size, size), 245, np.uint8)
    line = (30, 30, 30)
    c = size // 2
    def B(dist_ft, angle_deg):
        import math
        a = math.radians(angle_deg)
        return int(c + dist_ft * px_per_ft * math.cos(a)), int(c - dist_ft * px_per_ft * math.sin(a))
    bases = [B(base_path_ft, 90), B(base_path_ft, 0), B(base_path_ft, 270), B(base_path_ft, 180)]
    for i in range(4):
        cv2.line(img, bases[i], bases[(i + 1) % 4], line, 2)
    for b in bases:
        cv2.circle(img, b, int(3 * px_per_ft), (0, 0, 200), -1)
    mound = B(base_path_ft * 0.66, 90)
    cv2.circle(img, mound, int(9 * px_per_ft), line, 2)
    return img


def draw_field(sport: str, **kw) -> np.ndarray:
    if sport == "soccer":
        return draw_pitch(kw.get("length_m", 105.0), kw.get("width_m", 68.0))
    if sport == "baseball":
        return draw_diamond(kw.get("base_path_ft", 90.0))
    return draw_court(kw.get("width_ft", 94.0), kw.get("height_ft", 50.0))
