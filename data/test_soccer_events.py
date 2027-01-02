"""Feed a scripted mock detection stream into SoccerEventDetector + soccer stats."""
import sys
sys.path.insert(0, ".")
from src.soccer_events import SoccerEventDetector, xg_from_position
from src.stats import compute_soccer_stats

LENGTH, WIDTH = 105.0, 68.0


class FakeMapper:
    """Linear px->m mapping so xG and field coords work without a homography."""
    H = [[1.0]]
    def to_court(self, pt):
        return pt[0] / 10.0, pt[1] / 10.0
    def on_court(self, c, margin=2.0):
        return -margin <= c[0] <= LENGTH + margin and -margin <= c[1] <= WIDTH + margin


mapper = FakeMapper()
ev = SoccerEventDetector(hold_distance_px=60, loose_buffer=5, shot_distance_px=90,
                         min_release_speed=4.0, mouth_radius_px=30,
                         length_m=LENGTH, width_m=WIDTH)
teams = {1: 0, 2: 0, 3: 1, 4: 1}
# left goal in image px; its court x maps to 5.5m -> treated as goal_x = 0
goal = {"box": [40, 300, 70, 360]}  # goal center (55, 330)

def player(tid, x, y):
    return {"track_id": tid, "box": [x - 20, y - 40, x + 20, y + 40], "conf": 0.9}

def ball(x, y):
    return {"box": [x - 8, y - 8, x + 8, y + 8], "conf": 0.9, "track_id": 99}

all_events = []
f = 0
def step(players, b):
    global f, all_events
    new = ev.update(f, players, b, goal, teams, mapper)
    ev.tick_airborne()
    all_events.extend(new)
    f += 1

# 1) player 1 (team 0) holds the ball, then passes to player 2 (team 0)
for _ in range(8):
    step([player(1, 300, 330), player(2, 500, 330)], ball(305, 335))
for i in range(6):  # ball in flight to player 2
    step([player(1, 300, 330), player(2, 500, 330)], ball(305 + (505 - 305) * i / 5, 335))
for _ in range(8):
    step([player(1, 300, 330), player(2, 500, 330)], ball(505, 335))

# 2) player 2 shoots at the left goal: ball flies to the mouth and through (goal)
for i in range(12):
    x = 505 + (30 - 505) * i / 11
    step([player(2, 500, 330), player(3, 700, 330)], ball(x, 330))
for i in range(4):  # ball continues past the goal line
    step([player(2, 500, 330), player(3, 700, 330)], ball(30 - i * 10, 330))
for _ in range(6):  # player 3 (team 1) collects
    step([player(2, 500, 330), player(3, 700, 330)], ball(705, 335))

# 3) player 3 shoots wide: comes within approach range of the goal but misses the mouth
for i in range(14):
    x = 705 + (100 - 705) * i / 13
    y = 335 + (400 - 335) * i / 13
    step([player(3, 700, 330), player(4, 800, 500)], ball(x, y))
for _ in range(16):  # ball parked near (100,400), never held: resolves as off_target
    step([player(3, 700, 330), player(4, 800, 500)], ball(100, 400))

# 4) player 4 (team 1) holds, shoots, ball stops in the mouth -> on target (save)
for _ in range(8):
    step([player(4, 800, 330), player(3, 700, 500)], ball(805, 335))
for i in range(10):
    x = 805 + (60 - 805) * i / 9
    step([player(4, 800, 330), player(3, 700, 500)], ball(x, 330))
for _ in range(10):  # ball parked in the mouth, slow
    step([player(4, 800, 330), player(3, 700, 500)], ball(58, 330))

# 5) player 4 holds, then player 1 (team 0) wins the ball -> duel (tackle) for team 0
for _ in range(8):
    step([player(4, 700, 335), player(1, 600, 330)], ball(705, 335))
for i in range(6):
    step([player(4, 700, 335), player(1, 600, 330)], ball(705 - (705 - 605) * i / 5, 335))
for _ in range(6):
    step([player(4, 700, 335), player(1, 600, 330)], ball(605, 335))

ev.finalize()
stats = compute_soccer_stats(all_events, possessions=ev.possessions, player_tracks=None,
                             teams=teams, fps=30.0, length_m=LENGTH)
types = [(e.type, e.team) for e in all_events]
print("events:", types)
print("team stats:", stats["teams"])
print("shots:", stats["shots"])

t0, t1 = stats["teams"][0], stats["teams"][1]
assert t0["passes"] == 1 and t0["pass_accuracy"] == 1.0, t0
assert t0["shots"] == 1 and t0["goals"] == 1 and t0["shots_on_target"] == 1, t0
assert 0 < t0["xg"] < 1, t0
assert t0["duels_won"] == 1 and t0["tackles"] == 1, t0
assert t1["shots"] == 2 and t1["shots_on_target"] == 1 and t1["goals"] == 0, t1
assert t1["pass_accuracy"] == 0.0, t1  # 0 completed passes, 1 lost duel
results = sorted(sh["result"] for sh in stats["shots"])
assert results == ["goal", "off_target", "on_target"], results
assert all(sh["xg"] is not None for sh in stats["shots"])
assert t0["possession_pct"] is not None and 0 < t0["possession_pct"] < 1
assert sum(t0["possession_thirds"]) >= 1
# xG sanity: close central shot (penalty-ish) is high, far wide shot is low
assert xg_from_position(11, 34, 0) > 0.6
assert xg_from_position(11, 34, 0) > xg_from_position(30, 20, 0) > xg_from_position(60, 60, 0)
print("ALL ASSERTIONS PASSED")
