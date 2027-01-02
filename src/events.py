"""Event detection: possession, shots, makes/misses, rebounds, turnovers, steals.

Heuristic state machine over per-frame ball + player tracks:
- possession: ball assigned to nearest player within hold_distance_px
- shot: ball leaves holder's hands with upward speed and travels toward the hoop
- make: ball passes through the rim cylinder while descending
- miss -> rebound credited to first player gaining possession (off/def by team)
- possession change without a shot = steal / turnover
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Event:
    type: str  # shot, make, miss, rebound, turnover, steal, possession
    frame: int
    team: int | None = None
    player: int | None = None
    court_xy: tuple[float, float] | None = None
    px: tuple[float, float] | None = None  # raw release point in frame pixels
    detail: str = ""
    xg: float | None = None  # expected goals of a shot (soccer), if court-mapped


@dataclass
class PossessionState:
    holder: int | None = None
    team: int | None = None
    loose_frames: int = 0


class EventDetector:
    def __init__(self, hold_distance_px: float = 60.0, loose_buffer: int = 8,
                 shot_distance_px: float = 70.0, min_release_speed: float = 4.0,
                 rim_radius_px: float = 25.0, block_distance_px: float = 70.0):
        self.hold_distance_px = hold_distance_px
        self.loose_buffer = loose_buffer
        self.shot_distance_px = shot_distance_px
        self.min_release_speed = min_release_speed
        self.rim_radius_px = rim_radius_px
        self.block_distance_px = block_distance_px
        self.possession = PossessionState()
        self.events: list[Event] = []
        self._ball_hist: list[tuple[int, float, float]] = []  # (frame, x, y)
        self._pending_shot: dict | None = None
        self._last_shot_team: int | None = None
        self._awaiting_rebound: bool = False
        # possession ledger: each entry {team, start, end, shot, outcome}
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

    def update(self, frame_idx: int, players: list, ball: dict | None, hoop: dict | None,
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
                    # ball in flight toward the rim is not a turnover; a settled change is
                    ball_in_flight = self._pending_shot is not None and self._pending_shot["frames_airborne"] < 8
                    if self.possession.holder is not None and not ball_in_flight:
                        if self.possession.team != teams.get(tid):
                            new_events.append(Event("turnover", frame_idx, team=self.possession.team,
                                                    player=self.possession.holder, detail="steal"))
                            new_events.append(Event("steal", frame_idx, team=teams.get(tid), player=tid))
                            self._close_possession(frame_idx, "turnover")
                        else:
                            new_events.append(Event("pass", frame_idx, team=teams.get(tid), player=tid))
                            self._close_possession(frame_idx, "pass")
                    elif self._cur_possession is not None:
                        # ball went loose and was re-secured: close the stale possession
                        self._close_possession(frame_idx, "loose")
                    self.possession.holder = tid
                    self.possession.team = teams[tid]
                    self.possession.loose_frames = 0
                    if self._cur_possession is None:
                        self._cur_possession = {"team": teams[tid], "start": frame_idx, "end": None,
                                                "shot": False, "outcome": None}
                    new_events.append(Event("possession", frame_idx, team=teams[tid], player=tid))
                else:
                    self.possession.loose_frames = 0
            else:
                self.possession.loose_frames += 1
                if self.possession.loose_frames > self.loose_buffer and self.possession.holder is not None:
                    # ball left hands
                    holder, team = self.possession.holder, self.possession.team
                    self.possession.holder = None
                    self._try_register_shot(frame_idx, holder, team, hoop, mapper, new_events)
        else:
            self.possession.loose_frames += 1
            if self.possession.loose_frames > self.loose_buffer and self.possession.holder is not None:
                holder, team = self.possession.holder, self.possession.team
                self.possession.holder = None
                self._try_register_shot(frame_idx, holder, team, hoop, mapper, new_events)

        # --- resolve pending shot against hoop ---
        if self._pending_shot is not None and hoop is not None and len(self._ball_hist) >= 3:
            hx1, hy1, hx2, hy2 = hoop["box"]
            hc = ((hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0)
            f, x, y = self._ball_hist[-1]
            dist = ((x - hc[0]) ** 2 + (y - hc[1]) ** 2) ** 0.5
            vy = self._ball_hist[-1][2] - self._ball_hist[-2][2]  # y down-positive; descending = vy > 0
            if dist <= self.shot_distance_px:
                self._pending_shot["approached"] = True
                self._awaiting_rebound = True
            if dist <= self.shot_distance_px:
                if vy > 0 and dist <= self.rim_radius_px + 8:
                    new_events.append(Event("make", f, team=self._pending_shot["team"],
                                            player=self._pending_shot["player"],
                                            court_xy=self._pending_shot.get("court_xy"), detail="ball through rim"))
                    self._last_shot_team = self._pending_shot["team"]
                    self._pending_shot = None
                    self._awaiting_rebound = False
            if self._pending_shot is not None:
                vx = self._ball_hist[-1][1] - self._ball_hist[-2][1]
                speed = (vx * vx + vy * vy) ** 0.5
                moving_away = vx * (hc[0] - x) + vy * (hc[1] - y) < 0
                if (speed >= self.min_release_speed and moving_away
                        and dist > self.rim_radius_px + 8):
                    # ball deflected away from the hoop: a block if an opponent is on it
                    tid, d = self._nearest_player(players, (x, y))
                    if tid is not None and teams.get(tid) != self._pending_shot["team"] \
                            and d <= self.block_distance_px:
                        new_events.append(Event("block", f, team=teams.get(tid), player=tid,
                                                detail=f"blocked T{self._pending_shot['team']} shot"))
                        self._last_shot_team = self._pending_shot["team"]
                        self._awaiting_rebound = True
                        self._pending_shot = None
                if self._pending_shot is not None:
                    airborne = self._pending_shot["frames_airborne"]
                    if airborne > 20 and self._pending_shot.get("approached"):
                        new_events.append(Event("miss", f, team=self._pending_shot["team"],
                                                player=self._pending_shot["player"],
                                                court_xy=self._pending_shot.get("court_xy")))
                        self._pending_shot = None
                    elif airborne > 30:
                        # never approached the hoop: it was a pass, not a shot
                        self._pending_shot = None

        # --- rebound: after a shot attempt that wasn't a make, first new possession ---
        if self._awaiting_rebound:
            for e in new_events:
                if e.type == "possession":
                    kind = "offensive" if e.team == self._last_shot_team else "defensive"
                    new_events.append(Event("rebound", e.frame, team=e.team, player=e.player, detail=kind))
                    self._awaiting_rebound = False
                    break

        self.events.extend(new_events)
        return new_events

    def _try_register_shot(self, frame_idx, holder, team, hoop, mapper, new_events):
        if len(self._ball_hist) >= 3 and hoop is not None:
            hx1, hy1, hx2, hy2 = hoop["box"]
            hc = ((hx1 + hx2) / 2.0, (hy1 + hy2) / 2.0)
            # release speed: ball moving up (vy < 0 in image coords) or fast
            vy = self._ball_hist[-1][2] - self._ball_hist[-3][2]
            vx = self._ball_hist[-1][1] - self._ball_hist[-3][1]
            speed = (vx ** 2 + vy ** 2) ** 0.5
            f0, x0, y0 = self._ball_hist[-1]
            dist_hoop = ((x0 - hc[0]) ** 2 + (y0 - hc[1]) ** 2) ** 0.5
            court_xy = mapper.to_court((x0, y0)) if mapper and mapper.H is not None else None
            if speed >= self.min_release_speed * 2 and dist_hoop < 600:
                self._pending_shot = {"frame": frame_idx, "player": holder, "team": team,
                                      "frames_airborne": 0, "court_xy": court_xy, "px": (x0, y0),
                                      "approached": False}
                self._last_shot_team = team
                new_events.append(Event("shot", frame_idx, team=team, player=holder, court_xy=court_xy,
                                        px=(x0, y0), detail=f"release speed {speed:.1f}px/f"))
                if self._cur_possession is not None and self._cur_possession["team"] == team:
                    self._cur_possession["shot"] = True
        else:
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
