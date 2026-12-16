"""Team assignment: cluster player jersey colors into two teams, optionally
anchored by a seeded 'our team' player.
"""
from __future__ import annotations

import cv2
import numpy as np


def classify_teams(player_colors: dict[int, np.ndarray], seed_track_id: int | None = None) -> dict[int, int]:
    """player_colors: {track_id: mean HSV of jersey}. Returns {track_id: team 0|1}.

    If seed_track_id is given, that track is team 0 ('our team') and the nearest
    cluster centroid to the other players becomes team 1.
    """
    if not player_colors:
        return {}
    ids = list(player_colors.keys())
    X = np.array([player_colors[i] for i in ids], dtype=np.float64)

    if seed_track_id is not None and seed_track_id in player_colors:
        seed_color = player_colors[seed_track_id].reshape(1, -1)
        others = np.array([c for tid, c in player_colors.items() if tid != seed_track_id], dtype=np.float64)
        if len(others) == 0:
            return {tid: 0 for tid in ids}
        # farthest-cluster centroid via simple 2-means on others+seed
        centroid_other = others.mean(axis=0).reshape(1, -1)
        out = {}
        for tid, c in player_colors.items():
            c = c.reshape(1, -1)
            d_seed = float(np.linalg.norm(cv2.cvtColor(c.astype(np.float32).reshape(1, 1, 3), cv2.COLOR_HSV2BGR).astype(np.float64) -
                                          cv2.cvtColor(seed_color.astype(np.float32).reshape(1, 1, 3), cv2.COLOR_HSV2BGR).astype(np.float64)))
            d_other = float(np.linalg.norm(cv2.cvtColor(c.astype(np.float32).reshape(1, 1, 3), cv2.COLOR_HSV2BGR).astype(np.float64) -
                                           cv2.cvtColor(centroid_other.astype(np.float32).reshape(1, 1, 3), cv2.COLOR_HSV2BGR).astype(np.float64)))
            out[tid] = 0 if d_seed <= d_other else 1
        return out

    # Unsupervised: 2-means on HSV (hue weighted)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    Xw = X.copy()
    Xw[:, 0] *= 2.0  # hue matters most
    _, labels, centers = cv2.kmeans(Xw.astype(np.float32), 2, None, crit, 5, cv2.KMEANS_PP_CENTERS)
    return {tid: int(np.asarray(lbl).ravel()[0]) for tid, lbl in zip(ids, labels)}
