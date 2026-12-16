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
    """Blank top-down court image (BGR)."""
    w, h = int(width_ft * px_per_ft), int(height_ft * px_per_ft)
    img = np.full((h, w, 3), 245, np.uint8)
    line = (30, 30, 30)
    lw = 2

    def P(x, y):
        return int(x * px_per_ft), int(y * px_per_ft)

    # Boundary + half court
    cv2.rectangle(img, P(0, 0), P(width_ft, height_ft), line, lw)
    cv2.line(img, P(47, 0), P(47, height_ft), line, lw)
    cv2.circle(img, P(47, 25), int(6 * px_per_ft), line, lw)
    cv2.circle(img, P(47, 25), int(2 * px_per_ft), line, lw)

    for cx in (19.0, 75.0):
        left = cx < 47
        # Key (paint): 16 ft wide, from baseline to 19 ft
        kx1 = cx if left else cx - 16
        cv2.rectangle(img, P(kx1, 17), P(kx1 + 16, 33), line, lw)
        # Free-throw circle + rim
        cv2.circle(img, P(cx, 25), int(6 * px_per_ft), line, lw)
        cv2.circle(img, P(cx, 25), max(2, int(0.75 * px_per_ft)), (0, 0, 200), -1)
        # Restricted area arc (4 ft radius)
        cv2.ellipse(img, P(cx, 25), (int(4 * px_per_ft), int(4 * px_per_ft)), 0,
                    270 if left else 90, 90 if left else 270, line, lw)
        # 3pt arc (23.75 ft radius around the rim)
        cv2.ellipse(img, P(cx, 25), (int(23.75 * px_per_ft), int(23.75 * px_per_ft)), 0,
                    270 if left else 90, 90 if left else 270, line, lw)
        # Corner 3pt lines: straight segment from sideline (y=3) to where the arc intersects
        y_arc = 25.0 - np.sqrt(max(0.0, 23.75**2 - 22.0**2))  # arc crossing at 22 ft from rim laterally
        cv2.line(img, P(cx, 3), P(cx, y_arc), line, lw)
        cv2.line(img, P(cx, 47), P(cx, 50 - y_arc), line, lw)
    return img
