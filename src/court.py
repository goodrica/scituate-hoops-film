"""Court geometry: canonical court landmarks, homography calibration, court drawing.

Court coordinates are in feet, origin at the top-left corner of the full court,
x along the length (0..94), y along the width (0..50).
"""
from __future__ import annotations

import cv2
import numpy as np

# Canonical court landmarks (NBA dimensions, feet). Keys are short ids the user
# can click during seeding; the pipeline maps clicked image points to these.
COURT_LANDMARKS: dict[str, tuple[float, float]] = {
    "corner_tl": (0.0, 0.0),
    "corner_tr": (94.0, 0.0),
    "corner_bl": (0.0, 50.0),
    "corner_br": (94.0, 50.0),
    "half_tl": (47.0, 0.0),
    "half_tr": (47.0, 50.0),
    "key_tl": (47.0 - 19.0, 50.0 / 2 - 8.0),   # left key top-left (near half court)
    "key_tr": (47.0 - 19.0, 50.0 / 2 + 8.0),
    "key_bl": (19.0, 50.0 / 2 - 8.0),
    "key_br": (19.0, 50.0 / 2 + 8.0),
    "ft_left": (19.0, 25.0),
    "ft_right": (75.0, 25.0),
    "restrict_left": (19.0 + 4.0, 25.0),
    "restrict_right": (75.0 - 4.0, 25.0),
}


class CourtMapper:
    """Maps image pixels to court feet via homography from seeded calibration points."""

    def __init__(self, width_ft: float = 94.0, height_ft: float = 50.0):
        self.width_ft = width_ft
        self.height_ft = height_ft
        self.H: np.ndarray | None = None  # image -> court

    def calibrate(self, calibration: dict[str, list[float]]):
        """calibration: {landmark_id: [x_px, y_px], ...} with >= 4 points."""
        src, dst = [], []
        for lid, px in calibration.items():
            if lid in COURT_LANDMARKS:
                src.append(px)
                dst.append(COURT_LANDMARKS[lid])
        if len(src) < 4:
            raise ValueError("Need at least 4 court calibration points")
        src = np.array(src, dtype=np.float32)
        dst = np.array(dst, dtype=np.float32)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            raise ValueError("Homography estimation failed")
        self.H = H
        self.calib_mask = mask

    def to_court(self, point_px: tuple[float, float]) -> tuple[float, float] | None:
        if self.H is None:
            return None
        p = np.array([point_px[0], point_px[1], 1.0], dtype=np.float64)
        out = self.H @ p
        if out[2] == 0:
            return None
        return float(out[0] / out[2]), float(out[1] / out[2])

    def on_court(self, court_pt: tuple[float, float], margin: float = 2.0) -> bool:
        x, y = court_pt
        return -margin <= x <= self.width_ft + margin and -margin <= y <= self.height_ft + margin


def draw_court(width_ft: float = 94.0, height_ft: float = 50.0,
               px_per_ft: float = 12.0) -> np.ndarray:
    """Blank top-down court image (BGR), NBA dimensions:
    94x50 ft, rim center 5.25 ft from each baseline, key 16 ft wide x 19 ft long,
    FT circle r=6 ft at the FT line (19 ft), restricted arc r=4 ft around the rim,
    3pt arc r=23.75 ft around the rim with straight corner lines 3 ft off the
    sidelines (22 ft from the rim laterally), center circle r=6 ft (inner r=2 ft).
    """
    w, h = int(width_ft * px_per_ft), int(height_ft * px_per_ft)
    img = np.full((h, w, 3), 245, np.uint8)
    line = (30, 30, 30)
    lw = 2

    def P(x, y):
        return int(round(x * px_per_ft)), int(round(y * px_per_ft))

    mid_x, mid_y = width_ft / 2.0, height_ft / 2.0
    rim_xs = [5.25, width_ft - 5.25]          # rim centers
    ft_xs = [19.0, width_ft - 19.0]           # free-throw line / end of key

    # Boundary, half-court line, center circles
    cv2.rectangle(img, P(0, 0), P(width_ft, height_ft), line, lw)
    cv2.line(img, P(mid_x, 0), P(mid_x, height_ft), line, lw)
    cv2.circle(img, P(mid_x, mid_y), int(6 * px_per_ft), line, lw)
    cv2.circle(img, P(mid_x, mid_y), int(2 * px_per_ft), line, lw)

    for rim_x, ft_x in zip(rim_xs, ft_xs):
        left = rim_x < mid_x
        # Key (paint): from baseline to FT line (19 ft), 16 ft wide centered
        kx1 = 0.0 if left else width_ft - 19.0
        cv2.rectangle(img, P(kx1, mid_y - 8), P(kx1 + 19, mid_y + 8), line, lw)
        # Free-throw circle (r=6) centered on the FT line
        cv2.circle(img, P(ft_x, mid_y), int(6 * px_per_ft), line, lw)
        # Rim
        cv2.circle(img, P(rim_x, mid_y), max(2, int(0.75 * px_per_ft)), (0, 0, 200), -1)
        # Restricted area: r=4 arc around the rim, opening toward half court
        cv2.ellipse(img, P(rim_x, mid_y), (int(4 * px_per_ft), int(4 * px_per_ft)), 0,
                    270 if left else 90, 90 if left else 270, line, lw)
        # 3pt arc: r=23.75 around the rim, truncated by the corner lines at y=3 / y=47
        dx = (23.75 ** 2 - (mid_y - 3.0) ** 2) ** 0.5   # arc x-offset at the corner line
        x_arc = rim_x + dx if left else rim_x - dx
        a0 = 270 if left else 90
        a1 = 90 if left else 270
        cv2.ellipse(img, P(rim_x, mid_y), (int(23.75 * px_per_ft), int(23.75 * px_per_ft)), 0, a0, a1, line, lw)
        # Corner 3pt lines: straight, 3 ft off each sideline, baseline to arc intersection
        for y_side in (3.0, height_ft - 3.0):
            cv2.line(img, P(0 if left else width_ft, y_side), P(x_arc, y_side), line, lw)
    return img
