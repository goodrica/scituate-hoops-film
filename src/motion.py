"""Camera-motion compensation for seeds.

Estimates the 2D homography between consecutive frames (ORB features + RANSAC)
and accumulates it, giving a frame-0 -> current-frame mapping. Seed points and
rectangles are warped with it so they stay glued to the same real-world spot
as the camera pans/zooms.
"""
from __future__ import annotations

import cv2
import numpy as np


class CameraMotion:
    """Keyframe-anchored camera motion. Matches each frame to a recent keyframe
    (not frame-to-frame chaining, which drifts), and re-anchors the keyframe
    every K frames or when too few inliers are found (scene cuts / fast pans)."""

    def __init__(self, keyframe_interval: int = 15, min_inliers: int = 25, scale: float = 0.33):
        self.H_cum = np.eye(3, dtype=np.float64)      # frame0 -> current frame
        self.H_key = np.eye(3, dtype=np.float64)      # frame0 -> current keyframe
        self.key_gray: np.ndarray | None = None
        self.key_kp = None
        self.key_des = None
        self._orb = cv2.ORB_create(1500)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.keyframe_interval = keyframe_interval
        self.min_inliers = min_inliers
        self.scale = scale  # motion is estimated on downscaled frames; H is in full-res coords
        self.frames = 0
        self.since_key = 0
        self.locked = 0
        self.history: list[np.ndarray] = []  # H_cum per frame (frame0 -> frame i)

    def _match(self, gray):
        """Estimate keyframe->current homography. ECC (robust for pan/zoom) with
        ORB+RANSAC fallback. Returns H in full-resolution coordinates."""
        s = self.scale
        S = np.array([[s, 0, 0], [0, s, 0], [0, 0, 1]], dtype=np.float64)
        Sinv = np.array([[1 / s, 0, 0], [0, 1 / s, 0], [0, 0, 1]], dtype=np.float64)
        H_s = None
        # ECC refinement against the keyframe
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 1e-3)
            res = cv2.findTransformECC(self.key_gray, gray, np.eye(3, dtype=np.float32),
                                       cv2.MOTION_HOMOGRAPHY, criteria, None, 5)
            # OpenCV returns either (H,) or (retval, H) depending on version
            H_s = res[-1] if isinstance(res, tuple) else res
            H_s = np.asarray(H_s, dtype=np.float64)
            if H_s.shape != (3, 3):
                H_s = None
        except cv2.error:
            H_s = None
        if H_s is None or not np.isfinite(H_s).all():
            # ORB + RANSAC fallback
            kp, des = self._orb.detectAndCompute(gray, None)
            if self.key_des is not None and des is not None and len(self.key_kp) >= 10 and len(kp) >= 10:
                matches = self._matcher.knnMatch(self.key_des, des, k=2)
                good = [m for m, n in matches if m.distance < 0.75 * n.distance]
                if len(good) >= self.min_inliers:
                    src = np.float32([self.key_kp[m.queryIdx].pt for m in good])
                    dst = np.float32([kp[m.trainIdx].pt for m in good])
                    H_s, _ = cv2.findHomography(src, dst, cv2.RANSAC, 3.0 / s)
        if H_s is None or not np.isfinite(H_s).all():
            kp, des = self._orb.detectAndCompute(gray, None)
            return None, kp, des
        # scaled coords -> full-resolution coords: H_full = S^-1 @ H_s @ S
        return (Sinv @ H_s @ S), None, None


    def update(self, frame: np.ndarray) -> np.ndarray:
        """Call once per frame. Returns H_cum (frame0 -> current frame)."""
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale) if self.scale != 1.0 else frame
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.frames += 1
        if self.key_gray is None:
            kp, des = self._orb.detectAndCompute(gray, None)
            self.key_gray, self.key_kp, self.key_des = gray, kp, des
            self.since_key = 0
            self.history.append(self.H_cum.copy())
            return self.H_cum
        H, kp, des = self._match(gray)
        self.since_key += 1
        if H is not None and self._plausible(H @ self.H_key, frame.shape):
            self.H_cum = H @ self.H_key
            self.locked += 1
        if H is None or self.since_key >= self.keyframe_interval or not self._plausible(self.H_cum, frame.shape):
            # re-anchor keyframe (handles drift and scene cuts)
            kp, des = self._orb.detectAndCompute(gray, None)
            self.key_gray, self.key_kp, self.key_des = gray, kp, des
            self.H_key = self.H_cum.copy()
            self.since_key = 0
        self.history.append(self.H_cum.copy())
        return self.H_cum

    def warp_between(self, pt: tuple[float, float], from_frame: int, to_frame: int) -> tuple[float, float]:
        """Map a point expressed in from_frame's pixels into to_frame's pixels."""
        n = len(self.history)
        f0 = max(0, min(from_frame, n - 1))
        f1 = max(0, min(to_frame, n - 1))
        H = self.history[f1] @ np.linalg.inv(self.history[f0])
        p = np.array([pt[0], pt[1], 1.0])
        out = H @ p
        if abs(out[2]) < 1e-9:
            return pt
        return float(out[0] / out[2]), float(out[1] / out[2])

    def _plausible(self, H: np.ndarray, shape: tuple, margin: float = 0.75) -> bool:
        """Reject homographies that throw the frame center far outside the image."""
        h, w = shape[:2]
        c = np.array([w / 2, h / 2, 1.0])
        out = H @ c
        if abs(out[2]) < 1e-9:
            return False
        x, y = out[0] / out[2], out[1] / out[2]
        return -margin * w <= x <= (1 + margin) * w and -margin * h <= y <= (1 + margin) * h

    def warp_point(self, pt: tuple[float, float]) -> tuple[float, float]:
        p = np.array([pt[0], pt[1], 1.0])
        out = self.H_cum @ p
        if abs(out[2]) < 1e-9:
            return pt
        return float(out[0] / out[2]), float(out[1] / out[2])

    def warp_rect(self, rect: list[float]) -> list[float]:
        x1, y1, x2, y2 = rect
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        w = [self.warp_point(c) for c in corners]
        xs, ys = [c[0] for c in w], [c[1] for c in w]
        return [min(xs), min(ys), max(xs), max(ys)]

    def warp_rect_between(self, rect: list[float], from_frame: int, to_frame: int) -> list[float]:
        x1, y1, x2, y2 = rect
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        w = [self.warp_between(c, from_frame, to_frame) for c in corners]
        xs, ys = [c[0] for c in w], [c[1] for c in w]
        return [min(xs), min(ys), max(xs), max(ys)]
