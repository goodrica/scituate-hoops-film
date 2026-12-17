"""Automatic chunking of full-game footage.

Drop a large video into data/full_games/ and run:
  python -m src.chunker --watch data/full_games     # poll and split new files automatically
  python -m src.chunker --video data/full_games/game.mp4   # split one file now

Chunks are cut at scene cuts (camera moves) and at a max chunk length, written to
data/chunks/<game>/chunk_XXXX.mp4 with a manifest.json mapping each chunk to its
absolute frame range. If a game-level seeds file exists
(data/full_games/<game>.seeds.json), per-chunk seed files are generated with
frame indices translated to chunk-local frames.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import cv2

MAX_CHUNK_SECONDS = 120.0
SCENE_DIFF_THRESH = 28.0      # mean abs diff on downscaled gray frames
SAMPLE_EVERY = 5              # frames between scene-cut samples
MIN_CHUNK_SECONDS = 20.0


def detect_scene_cuts(video: str) -> tuple[list[float], float, int]:
    """Return (cut_times_seconds, fps, total_frames) using frame-difference sampling."""
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cuts: list[float] = []
    prev = None
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % SAMPLE_EVERY == 0:
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype("float32")
            if prev is not None:
                diff = float(abs(gray - prev).mean())
                if diff > SCENE_DIFF_THRESH:
                    cuts.append(idx / fps)
            prev = gray
        idx += 1
    cap.release()
    return cuts, fps, total


def plan_chunks(video: str, max_chunk_s: float = MAX_CHUNK_SECONDS,
                min_chunk_s: float = MIN_CHUNK_SECONDS) -> tuple[list[tuple[float, float]], float, int]:
    cuts, fps, total = detect_scene_cuts(video)
    duration = total / fps
    # split points: scene cuts plus regular max-length boundaries
    points = {round(i * max_chunk_s, 3) for i in range(1, int(duration / max_chunk_s) + 1)}
    points.update(round(c, 3) for c in cuts if min_chunk_s < c < duration - min_chunk_s)
    bounds = sorted({0.0, duration} | points)
    # merge segments shorter than min_chunk into the previous one
    planned: list[tuple[float, float]] = []
    start = 0.0
    for b in bounds[1:]:
        if b - start < min_chunk_s and planned:
            continue  # extend previous segment to b
        if b - start < min_chunk_s and not planned and b < duration:
            continue
        planned.append((start, b))
        start = b
    if planned and planned[-1][1] < duration:
        planned[-1] = (planned[-1][0], duration)
    return planned, fps, total


def split_video(video: str, out_dir: Path, max_chunk_s: float = MAX_CHUNK_SECONDS,
                min_chunk_s: float = MIN_CHUNK_SECONDS) -> dict:
    game = Path(video).stem
    out_dir = out_dir / game
    out_dir.mkdir(parents=True, exist_ok=True)
    planned, fps, total = plan_chunks(video, max_chunk_s, min_chunk_s)
    chunks = []
    for i, (s, e) in enumerate(planned):
        out = out_dir / f"chunk_{i:03d}.mp4"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{s:.3f}", "-t", f"{e - s:.3f}",
                        "-i", video, "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                        "-an", str(out)], check=True)
        chunks.append({"file": str(out), "start_s": round(s, 3), "end_s": round(e, 3),
                       "start_frame": int(s * fps), "end_frame": int(e * fps)})
        print(f"  chunk_{i:03d}.mp4  {s:.1f}s-{e:.1f}s  frames {int(s*fps)}-{int(e*fps)}")
    manifest = {"game": game, "source": video, "fps": fps, "total_frames": total, "chunks": chunks}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{game}: {len(chunks)} chunks -> {out_dir}")
    translate_seeds(video, out_dir, manifest)
    return manifest


def translate_seeds(video: str, out_dir: Path, manifest: dict):
    """If data/full_games/<game>.seeds.json exists, write per-chunk seed files with
    frame indices translated to chunk-local frames."""
    game = Path(video).stem
    game_seeds = Path(video).parent / f"{game}.seeds.json"
    if not game_seeds.exists():
        return
    data = json.loads(game_seeds.read_text())
    for ch in manifest["chunks"]:
        start_f = ch["start_frame"]
        end_f = ch["end_frame"]
        local = json.loads(json.dumps(data))  # deep copy
        local["video"] = ch["file"]
        local["points"] = [p for p in data.get("points", []) if start_f <= p.setdefault("frame", 0) < end_f]
        for p in local["points"]:
            p["frame"] -= start_f
        local["areas"] = [a for a in data.get("areas", []) if start_f <= a.setdefault("frame", 0) < end_f]
        for a in local["areas"]:
            a["frame"] -= start_f
        local["events"] = [e for e in data.get("events", []) if start_f <= e.setdefault("frame", 0) < end_f]
        for e in local["events"]:
            e["frame"] -= start_f
        if local["points"] or local["areas"] or local["events"]:
            Path(ch["file"]).with_suffix(".seeds.json").write_text(json.dumps(local, indent=2))
    print(f"  translated game-level seeds -> {len(manifest['chunks'])} chunk seed files")


def process_new(full_dir: Path, chunks_root: Path) -> list:
    done_file = chunks_root / ".done.json"
    done = set(json.loads(done_file.read_text())["done"]) if done_file.exists() else set()
    manifests = []
    for vid in sorted(full_dir.glob("*.mp4")):
        if vid.name in done:
            continue
        print(f"splitting {vid.name} ...")
        manifests.append(split_video(str(vid), chunks_root))
        done.add(vid.name)
        done_file.write_text(json.dumps({"done": sorted(done)}))
    return manifests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None, help="split one video file now")
    ap.add_argument("--watch", default=None, help="folder to watch for new full-game videos")
    ap.add_argument("--once", default=None, help="process any new files in this folder once, then exit")
    ap.add_argument("--chunks-root", default="data/chunks")
    ap.add_argument("--max-chunk-seconds", type=float, default=MAX_CHUNK_SECONDS)
    ap.add_argument("--min-chunk-seconds", type=float, default=MIN_CHUNK_SECONDS)
    a = ap.parse_args()
    chunks_root = Path(a.chunks_root)
    chunks_root.mkdir(parents=True, exist_ok=True)
    if a.video:
        split_video(a.video, chunks_root, a.max_chunk_seconds, a.min_chunk_seconds)
    elif a.once:
        full_dir = Path(a.once)
        full_dir.mkdir(parents=True, exist_ok=True)
        process_new(full_dir, chunks_root)
    elif a.watch:
        full_dir = Path(a.watch)
        full_dir.mkdir(parents=True, exist_ok=True)
        print(f"watching {full_dir} for new videos (Ctrl+C to stop)...")
        while True:
            process_new(full_dir, chunks_root)
            time.sleep(15)
    else:
        ap.error("give --video or --watch")


if __name__ == "__main__":
    main()
