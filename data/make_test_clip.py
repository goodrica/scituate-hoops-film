"""Generate a synthetic 20s basketball clip for testing the pipeline.

Draws a court, two teams (red vs blue), a hoop, a referee, and a ball that is
dribbled, passed, and shot (one make, one miss -> rebound), then a steal.
"""
import cv2
import numpy as np

W, H, FPS, SEC = 1280, 720, 30, 20
N = FPS * SEC
out = cv2.VideoWriter("data/test_clip.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
rng = np.random.default_rng(7)

# court background
court = np.full((H, W, 3), (200, 170, 120), np.uint8)
cv2.rectangle(court, (40, 60), (W - 40, H - 60), (255, 255, 255), 3)
cv2.line(court, (W // 2, 60), (W // 2, H - 60), (255, 255, 255), 3)
HOOP = (W - 120, 200)  # hoop center px

def player(f, x, y, color, r=22):
    cv2.circle(court_f, (int(x), int(y)), r, color, -1)
    cv2.circle(court_f, (int(x), int(y - r - 8)), 9, (30, 30, 30), -1)

# scripted ball path: (t0, t1, x0,y0, x1,y1)
def ball_pos(t):
    segs = [
        (0, 120, (300, 500), (360, 520)),      # dribble-ish move with player 0
        (120, 180, (360, 520), (700, 430)),     # pass to teammate
        (180, 300, (700, 430), HOOP),           # shot -> make (ball goes through hoop)
        (300, 330, HOOP, (640, 560)),           # drop below rim
        (330, 450, (640, 560), (500, 600)),     # rebound scramble
        (450, 600, (500, 600), (950, 400)),     # steal + breakaway
        (600, N - 1, (950, 400), (300, 520)),   # loose ball back
    ]
    for t0, t1, p0, p1 in segs:
        if t0 <= t <= t1:
            u = (t - t0) / max(1, t1 - t0)
            if t0 == 180:  # arc toward hoop
                x = p0[0] + (p1[0] - p0[0]) * u
                y = p0[1] + (p1[1] - p0[1]) * u - 120 * np.sin(np.pi * u)
                return x, y
            return p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u
    return 300, 520

for f in range(N):
    court_f = court.copy()
    # hoop
    cv2.circle(court_f, HOOP, 16, (0, 0, 255), 3)
    cv2.line(court_f, HOOP, (HOOP[0], HOOP[1] - 60), (0, 0, 255), 4)
    # referee (grey)
    cv2.circle(court_f, (W // 2 + 80, 600), 20, (128, 128, 128), -1)
    # team 0 (red): players 0,1 ; team 1 (blue): players 2,3
    bx, by = ball_pos(f)
    p0 = (bx - 30, by + 10) if f < 450 else (300, 500)
    player(f, *p0, (40, 40, 220))
    player(f, 700, 430, (40, 40, 220))
    player(f, 950, 400, (220, 100, 40))
    player(f, 500, 600, (220, 100, 40))
    # ball
    cv2.circle(court_f, (int(bx), int(by)), 9, (0, 140, 255), -1)
    out.write(court_f)
out.release()
print("wrote data/test_clip.mp4")
