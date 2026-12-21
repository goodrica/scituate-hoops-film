# Master Project Planner — Basketball Game-Film Analysis

Scituate (white, our team) vs Cohasset (navy). Goal: pro-style film analysis from raw
video — shot chart, shot %, rebounds, turnovers, heatmap.

## Done
- [x] Research: E-BARD YOLOv8n (HF) for ball/hoop/player/ref detection; ByteTrack tracking
- [x] Pipeline: detection -> tracking -> camera-motion-compensated seeds -> events -> stats
- [x] Windows seeding app (`run_seeder.bat`): frame-aware clicks for ball/rim/refs/players/coach/bench/ignore + court landmarks + team names
- [x] Camera-motion compensation (`src/motion.py`, ECC+ORB keyframes) so seeds follow pan/zoom
- [x] Verified on clips 20261205_140707.mp4 and 20261205_140906.mp4 (events + annotated video)
- [x] Web viewer staged in `web/` (Netlify site `scituate-cohasset-film` created)

## In progress
- [ ] Deploy viewer to Netlify (blocked in sandbox; run `npx netlify-cli deploy --prod --dir .` in `web/`)
- [ ] Push this repo to GitHub and share with collaborator

## UI staging
- [x] File menu (top-left): Save Project (bundles seeds+outputs into .project.json), Export pipeline seeds, Exit — done 2026-12-17
- [x] Report menu: Print Stats Report (formatted clip/game stats window + Windows print) — staged 2026-12-17

## Multi-sport (see MULTISPORT_PLAN.md)
- [x] Phase 1: launcher sport-picker (Basketball/Soccer/Baseball) + per-sport configs — done 2026-12-17
- [~] Phase 2: Soccer — STAGED 2026-12-17: tabbed launcher, pitch diagram (src/field.py), dual HF models
      (yolo11 players+refs, yolov9 ball), pipeline --sport, seeded goal anchor; TODO: verify on real broadcast
      soccer footage, shots-on-goal/foul events, pitch heatmap
- [ ] Phase 3: Baseball — diamond diagram, pitch/hit/out events, scoreboard OCR
- [ ] Per-sport HF model registry with download-on-first-run

## Next up
- [x] Possession ledger + turnover tracking ("no-shot" possessions counted) — done 2026-12-14
- [x] Quick event-tag buttons in seeder (steal/traveling/double dribble/...) + JSONL training-label export — done 2026-12-14
- [ ] Seed 4+ court landmarks per clip -> real shot chart + heatmap
- [ ] Filter glitch-speed false-positive shots (clip1 f989, clip2 f1191)
- [ ] Jersey-number OCR (PARSeq) so stats attach to player numbers
- [ ] Use exported human tags to fine-tune an event-classification model for future runs
- [ ] **Learning flywheel (seed -> train -> better auto-detection)**: `src/training.py` to convert
      frame-stamped seeds into a YOLO fine-tune dataset (motion-warp labels onto unseeded frames),
      and JSONL event tags into a temporal event classifier dataset; fine-tune YOLOv8n per venue/sport;
      cache court homography per venue so landmarks don't need re-clicking
- [x] Full-game support: auto-chunker (data/full_games -> scene-cut chunks), per-chunk seed translation, game_summary merge — done 2026-12-14
- [ ] HF GPU sandbox for long games (speed), optional frame stride
- [x] Web viewer + online Stats section + Web Seeder (browser seeding: click/drag seeds, event tags, frame scrub, localStorage + JSON download) — done 2026-12-17; deploy via `npx netlify-cli deploy --prod --dir .` in web/
- [ ] Web seeder server-side save (Netlify Function/Blobs) + video streaming from Wasabi bucket

## How to run
```bash
pip install -r requirements.txt
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('GabrieleGiudici/E-BARD-detection-models','BODD_yolov8n_0001.pt', local_dir='models/ebard')"
run_seeder.bat                 # seed a clip -> data/<clip>.seeds.json
python -m src.pipeline --video data/<clip>.mp4 --seeds data/<clip>.seeds.json --out outputs/<clip>
```

## Open questions
- Which full-game footage first (Wasabi bucket)?
- Do we want per-player shot charts once jersey OCR lands?
