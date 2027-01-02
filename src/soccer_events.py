"""Soccer event detection: passes, shots, goals, duels, possessions.

Heuristic state machine over per-frame ball + player tracks (mirrors events.py
but targets a seeded goal instead of a rim):
- possession: ball assigned to nearest player within hold_distance_px
- pass: ball transfers to a teammate (same team)
- shot: ball released with speed toward the seeded goal; resolved as
  goal (crossed the mouth), on_target (reached the mouth, saved), or
  off_target (approached the goal but missed the mouth). A release that
  never approaches the goal is cancelled - it was a pass.
- duel: possession changes to the opponent (tackle if direct, interception
  if the ball was loose first)
"""
from __future__ import annotations

import numpy as np

from .events import Event, PossessionState


def xg_from_position(x_m: float, y_m: float, goal_x_m: float,
                     goal_y_m: float = 34.0, post_half_m: float = 3.66) -> float:
    """Expected-goals heuristic: logistic in shot distance and goal-mouth angle."""
    dx = max(abs(x_m - goal_x_m), 1e-6)
    dy = y_m - goal_y_m
    dist = (dx * dx + dy * dy) ** 0.5
    angle_deg = float(np.degrees(2.0 * np.arctan2(post_half_m, dx)))
    logit = 1.5 - 0.14 * dist + 0.02 * angle_deg
    return float(1.0 / (1.0 + np.exp(-logit)))


class SoccerEventDetector:
    def __init__(self, hold_distance_px: float = 60.0, loose_buffer: int = 8,
                 shot_distance_px: float = 90.0, min_release_speed: float = 4.0,
                 mouth_radius_px: float = 30.0, max_shot_px: float = 900.0,
                 length_m: float = 105.0, width_m: float = 68.0):
        self.hold_distance_px = hold_distance_px
        self.loose_buffer = loose_buffer
        self.shot_distance_px = shot_distance_px
        self.min_release_speed = min_release_speed
        self.mouth_radius_px = mouth_radius_px
        self.max_shot_px = max_shot_px
        self.length_m = length_m
        self.width_m = width_m
        self.possession = PossessionState()
        self.events: list[Event] = []
        self._ball_hist: list[tuple[int, float, float]] = []  # (frame, x, y)
        self._pending_shot: dict | None = None
        self.possessions: list[dict] = []
        self._cur_possession: dict | None = None

    def _ball_center(self, ball: dict | None) -> tuple[float, float] | None:
        if ball is None:
            return None
        x1, y1, x2, y2 = ball["box"]
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def _nearest_player(self, players: list, pt: tuple[float, float]) -> tuple[int | None, float]:
        best, best_d = None, 1e9
        for p in players:
            x1, y1, x2, y2 = p["box"]
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            d = ((cx - pt[0]) ** 2 + (cy - pt[1]) ** 2) ** 0.5
            if d < best_d:
                best, best_d = p["track_id"], d
        return best, best_d

    def update(self, frame_idx: int, players: list, ball: dict | None, goal: dict | None,
               teams: dict[int, int], mapper=None) -> list[Event]:
        new_events: list[Event] = []
        bc = self._ball_center(ball)
        if bc is not None:
            self._ball_hist.append((frame_idx, bc[0], bc[1]))
            if len(self._ball_hist) > 30:
                self._ball_hist.pop(0)

        # --- possession ---
        if bc is not None and players:
            tid, d = self._nearest_player(players, bc)
            if d <= self.hold_distance_px and tid in teams:
                if self.possession.holder != tid:
                    ball_in_flight = self._pending_shot is not None and self._pending_shot["frames_airborne"] < 8
                    if self.possession.holder is not None and not ball_in_flight:
                        if self.possession.team != teams.get(tid):
                            new_events.append(Event("duel", frame_idx, team=teams.get(tid), player=tid,
                                                    detail="tackle"))
                            self._close_possession(frame_idx, "lost_ball")
                        else:
                            new_events.append(Event("pass", frame_idx, team=teams.get(tid), player=tid,
                                                    detail=f"from:{self.possession.holder}"))
                            self._close_possession(frame_idx, "pass")
                    elif self._cur_possession is not None:
                        self._close_possession(frame_idx, "loose")
                    self.possession.holder = tid
                    self.possession.team = teams[tid]
                    self.possession.loose_frames = 0
                    if self._cur_possession is None:
                        start_xy = mapper.to_court(bc) if mapper is not None and mapper.H is not None else None
                        self._cur_possession = {"team": teams[tid], "start": frame_idx, "end": None,
                                                "shot": False, "outcome": None, "start_xy": start_xy}
                    new_events.append(Event("possession", frame_idx, team=teams[tid], player=tid))
                else:
                    self.possession.loose_frames = 0
            else:
                self.possession.loose_frames += 1
                if self.possession.loose_frames > self.loose_buffer and self.possession.holder is not None:
                    holder, team = self.possession.holder, self.possession.team
                    self.possession.holder = None
                    self._try_register_shot(frame_idx, holder, team, goal, mapper, new_events)
        else:
            self.possession.loose_frames += 1
            if self.possession.loose_frames > self.loose_buffer and self.possession.holder is not None:
                holder, team = self.possession.holder, self.possession.team
                self.possession.holder = None
                self._try_register_shot(frame_idx, holder, team, goal, mapper, new_events)

        # --- resolve pending shot against the goal ---
        if self._pending_shot is not None and goal is not None and bc is not None:
            gx1, gy1, gx2, gy2 = goal["box"]
            gc = ((gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0)
            dist = ((bc[0] - gc[0]) ** 2 + (bc[1] - gc[1]) ** 2) ** 0.5
            ps = self._pending_shot
            ps["min_dist"] = min(ps["min_dist"], dist)
            if dist <= self.shot_distance_px:
                ps["approached"] = True
            if dist <= self.mouth_radius_px:
                ps["in_mouth"] = True
            speed = 0.0
            if len(self._ball_hist) >= 2:
                _, x0, y0 = self._ball_hist[-2]
                speed = ((bc[0] - x0) ** 2 + (bc[1] - y0) ** 2) ** 0.5
            if ps["in_mouth"] and dist <= self.shot_distance_px and dist > ps["min_dist"] + 6:
                # ball entered the mouth and kept going: crossed the line near the goal
                self._resolve_shot("goal", new_events)
            elif ps["in_mouth"] and ps["frames_airborne"] > 18 and speed < 2.0:
                self._resolve_shot("on_target", new_events)
            elif ps["approached"] and not ps["in_mouth"] and ps["frames_airborne"] > 20:
                self._resolve_shot("off_target", new_events)
            elif ps["frames_airborne"] > 30 and not ps["approached"]:
                # never approached the goal: it was a pass/clear, not a shot
                self._pending_shot = None

        self.events.extend(new_events)
        return new_events

    def _try_register_shot(self, frame_idx, holder, team, goal, mapper, new_events):
        if len(self._ball_hist) < 3 or goal is None:
            return
        gx1, gy1, gx2, gy2 = goal["box"]
        gc = ((gx1 + gx2) / 2.0, (gy1 + gy2) / 2.0)
        f0, x0, y0 = self._ball_hist[-1]
        vx = x0 - self._ball_hist[-3][1]
        vy = y0 - self._ball_hist[-3][2]
        speed = (vx * vx + vy * vy) ** 0.5
        dist_goal = ((x0 - gc[0]) ** 2 + (y0 - gc[1]) ** 2) ** 0.5
        toward_goal = (vx * (gc[0] - x0) + vy * (gc[1] - y0)) > 0
        if speed >= self.min_release_speed * 2 and dist_goal < self.max_shot_px and toward_goal:
            field_xy = mapper.to_court((x0, y0)) if mapper is not None and mapper.H is not None else None
            goal_x = None
            if field_xy is not None and mapper is not None and mapper.H is not None:
                gc_xy = mapper.to_court(gc)
                if gc_xy is not None:
                    goal_x = 0.0 if gc_xy[0] < self.length_m / 2.0 else self.length_m
            xg = xg_from_position(field_xy[0], field_xy[1], goal_x) if field_xy and goal_x is not None else None
            self._pending_shot = {"frame": frame_idx, "player": holder, "team": team,
                                  "frames_airborne": 0, "field_xy": field_xy, "px": (x0, y0),
                                  "approached": False, "in_mouth": False, "min_dist": 1e9,
                                  "xg": xg, "goal_x": goal_x}
            if self._cur_possession is not None and self._cur_possession["team"] == team:
                self._cur_possession["shot"] = True

    def _resolve_shot(self, result: str, new_events: list[Event]):
        ps = self._pending_shot
        shot_ev = Event("shot", ps["frame"], team=ps["team"], player=ps["player"],
                        court_xy=ps["field_xy"], px=ps["px"], detail=f"result:{result}", xg=ps["xg"])
        new_events.append(shot_ev)
        new_events.append(Event(result, ps["frame"], team=ps["team"], player=ps["player"],
                                court_xy=ps["field_xy"], px=ps["px"], xg=ps["xg"]))
        self._pending_shot = None

    def tick_airborne(self):
        if self._pending_shot is not None:
            self._pending_shot["frames_airborne"] += 1

    def _close_possession(self, frame_idx: int, outcome: str):
        if self._cur_possession is not None:
            self._cur_possession["end"] = frame_idx
            self._cur_possession["outcome"] = outcome
            self.possessions.append(self._cur_possession)
            self._cur_possession = None

    def finalize(self):
        """Call at end of video to close any open possession."""
        if self._cur_possession is not None:
            self._close_possession(self._cur_possession["start"], "end_of_clip")
