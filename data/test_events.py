"""Feed a scripted mock detection stream into EventDetector + stats to validate logic."""
import sys
sys.path.insert(0, ".")
from src.events import EventDetector
from src.stats import compute_stats

ev = EventDetector(hold_distance_px=60, loose_buffer=5, shot_distance_px=70, min_release_speed=4.0, rim_radius_px=20)
teams = {1: 0, 2: 0, 3: 1, 4: 1}
hoop = {"box": [600, 150, 640, 190]}  # hoop center (620, 170)

def player(tid, x, y):
    return {"track_id": tid, "box": [x - 20, y - 40, x + 20, y + 40], "conf": 0.9}

def ball(x, y):
    return {"box": [x - 8, y - 8, x + 8, y + 8], "conf": 0.9, "track_id": 99}

all_events = []
f = 0
def step(players, b):
    global f, all_events
    new = ev.update(f, players, b, hoop, teams)
    ev.tick_airborne()
    all_events.extend(new)
    f += 1

# 1) player 1 (team 0) holds ball near (300,400) for 10 frames
for _ in range(10):
    step([player(1, 300, 400), player(3, 500, 400)], ball(305, 410))
# 2) shot: ball flies to hoop over 12 frames (up then down through rim)
for i in range(12):
    x = 305 + (620 - 305) * i / 11
    y = 410 + (170 - 410) * i / 11 - 60 * (1 - abs(2 * i / 11 - 1))
    step([player(1, 300, 400), player(3, 500, 400)], ball(x, y))
# 3) make: ball drops through rim
for i in range(6):
    step([player(1, 300, 400), player(3, 500, 400)], ball(620, 175 + i * 8))
# 4) player 1 grabs it again
for _ in range(8):
    step([player(1, 300, 400), player(3, 500, 400)], ball(305, 410))
# 5) missed shot by team 0: ball to hoop then away, then player 4 (team 1) rebounds
for i in range(12):
    x = 305 + (620 - 305) * i / 11
    y = 410 + (170 - 410) * i / 11 - 40 * (1 - abs(2 * i / 11 - 1))
    step([player(1, 300, 400), player(3, 500, 400)], ball(x, y))
for i in range(10):  # ball bounces off rim away
    step([player(1, 300, 400), player(4, 500, 450)], ball(700 + i * 5, 300 + i * 10))
for _ in range(6):   # player 4 (team 1) secures -> defensive rebound
    step([player(1, 300, 400), player(4, 720, 330)], ball(725, 340))
# 6) steal: player 1 (team 0) takes ball from player 4 (team 1) -> turnover for team 1
for _ in range(6):
    step([player(1, 720, 330), player(4, 730, 340)], ball(722, 335))

stats = compute_stats(all_events)
print("events:", [(e.type, e.team, e.player) for e in all_events])
print("team stats:", stats["teams"])
print("shots:", stats["shots"])
assert stats["teams"][0]["FGA"] == 2 and stats["teams"][0]["FGM"] == 1
assert stats["teams"][1]["def_rebounds"] == 1, stats["teams"]
assert stats["teams"][1]["turnovers"] == 1 and stats["teams"][0]["steals"] == 1, stats["teams"]
print("ALL ASSERTIONS PASSED")
