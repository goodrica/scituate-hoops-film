import sys, time
sys.path.insert(0, ".")
import cv2
from src.detection import Detector, load_seeds
from src.motion import CameraMotion

seeds = load_seeds("data/20261205_140707.seeds.json")
ignore = [a["rect"] for a in seeds["areas"] if a["label"] == "ignore"]
hoop_seed = next((p["x"], p["y"]) for p in seeds["points"] if p["label"] == "rim")
det = Detector("models/ebard/BODD_yolov8n_0001.pt", 0.25, 704)
motion = CameraMotion()
cap = cv2.VideoCapture("data/20261205_140707.mp4")
i = 0
t0 = time.time()
while True:
    ok, f = cap.read()
    if not ok:
        break
    motion.update(f)
    if i % 150 == 0:
        w = motion.warp_point(hoop_seed)
        d = det.detect(f, i, seeds, [motion.warp_rect(r) for r in ignore], w)
        hc = None
        if d.hoop:
            b = d.hoop["box"]
            hc = (round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2))
        err = round(((hc[0] - w[0]) ** 2 + (hc[1] - w[1]) ** 2) ** 0.5) if hc else None
        print(f"frame {i}: warped rim=({w[0]:.0f},{w[1]:.0f}) hoop center={hc} err={err}px locked={motion.locked}/{motion.frames}", flush=True)
    i += 1
print(f"{i} frames in {time.time()-t0:.0f}s")
