# Multi-Sport Game-Film Analysis (Basketball / Soccer / Baseball)

One program ("Film Studio") that turns raw game video into stats: shot/field chart,
heatmap, event log, and per-team stats. **Basketball** is fully built out (shot chart,
shot %, rebounds, turnovers/steals, ball heatmap on a court diagram); **soccer** and
**baseball** engines are staged behind their own launcher tabs with per-sport configs,
labels, event tags, and field diagrams. Built on open models from Hugging Face and
open-source tooling.

## Sports (master program)

`launcher.py` (via `basketball_film.bat`) opens with three tabs — Basketball, Soccer,
Baseball. Each tab opens the seeder configured from `configs/sports/<sport>.yaml`, and
the pipeline runs per sport:

```bash
python -m src.pipeline --video data/clip.mp4 --seeds data/clip.seeds.json --sport soccer
```

The web app has a section per sport: basketball on the home/stats/seeder pages, soccer
and baseball at `sport.html?sport=soccer` / `sport.html?sport=baseball`.

## What it leverages (already-built pieces)

| Piece | Source | License |
|---|---|---|
| Ball / hoop / player / referee detection | [E-BARD YOLOv8n](https://huggingface.co/GabrieleGiudici/E-BARD-detection-models) (Hugging Face, `BODD_yolov8n_0001.pt`) | CC-BY-4.0 |
| Multi-object tracking | ByteTrack via `supervision` | open source |
| Court mapping | Homography from court calibration points (click-to-seed) | ours |
| Team assignment | Jersey-color clustering (k-means), anchored by your seeded player | ours |
| Event logic (shots, makes, rebounds, turnovers, steals) | heuristic state machine in `src/events.py` | ours |

Related end-to-end projects we studied and borrowed ideas from:
[HoopVision](https://github.com/Perceptron04/HoopVision),
[nba-vision](https://github.com/j7yn/nba-vision),
[basketball_analysis](https://github.com/ROBERT-ADDO-ASANTE-DARKO/basketball_analysis),
[AI_BasketBall_Analysis_v1](https://github.com/HanaFEKI/AI_BasketBall_Analysis_v1).

## Setup

```bash
pip install -r requirements.txt
# download the detection weights (one-time)
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('GabrieleGiudici/E-BARD-detection-models','BODD_yolov8n_0001.pt', local_dir='models/ebard')"
```

## Usage

**Double-click `Basketball Film Studio.lnk` on the Desktop** (or `basketball_film.bat`
in the project folder). On launch it automatically: (1) `git pull`s the latest code
from GitHub, (2) installs/updates Python dependencies, (3) chunks any new videos in
`data/full_games/`, then (4) opens the seeder app. To recreate the Desktop shortcut:
`powershell -File make_shortcut.ps1`.

Manual steps:

1. Seed the video with the Windows seeding app (recommended):

   ```bash
   run_seeder.bat        # or: python seeder_app.py
   ```

   In the app: **Open Video**, play/scrub with the slider or arrow keys
   (space = play/pause, ←/→ = 1 frame, ,/. = 10 frames), pick a label, and click.
   - Point labels (click): ball, rim (click BOTH baskets — scrub to the other end),
     referee, our player, their player, coach, court landmark (pick the landmark
     from the dropdown first)
   - Area labels (click-drag): bench, ignore (e.g. the far basket / spectators)
   - **Save Seeds** writes `<video>.seeds.json`; **Export pipeline seeds.json**
     writes the flat format the pipeline consumes.

   Non-GUI alternative:
   ```bash
   python -m src.seed_ui --video data/your_clip.mp4 --out configs/seeds.json
   ```

   Seeds are camera-motion compensated: the pipeline warps every seed each frame by a
   pan/zoom homography (`src/motion.py`), so a click made at frame 0 stays glued to
   the same spot as the camera moves. Ignore zones, rim anchor, and team anchor all
   follow the video.

2. Run the pipeline (accepts either the app's `.seeds.json` or the exported flat format):

   ```bash
   python -m src.pipeline --video data/your_clip.mp4 --seeds data/your_clip.seeds.json --out outputs/clip1
   ```

Outputs land in `outputs/`:

- `annotated.mp4` — video with boxes, track ids, team colors, event labels
- `shot_chart.png` — makes (green circles) / misses (red X) on a court diagram
- `heatmap.png` — ball-location heatmap on the court
- `team_stats.csv` — FGM/FGA/FG%, 3PM/3PA, off/def rebounds, turnovers, steals per team
- `shots.csv` — every shot with court coordinates (feet)
- `events.json` / `stats.json` — raw event stream and aggregated stats

## Web app (Netlify)

`web/` is a static site with three pages sharing `assets/manifest.json` (built by
`python data/build_web_manifest.py`):

- `index.html` — Home: clip cards with annotated videos
- `stats.html` — online **Stats**: team tables (FG/3PT/REB/TO/STL/possessions/no-shot TOs),
  shot chart, heatmap, event log, human tags per clip/game
- `seeder.html` — **Web Seeder**: play a clip, pick a label, click/drag to seed
  (points + bench/ignore areas), stamp event tags at the current frame, scrub with the
  slider or ,/. keys; seeds persist in browser localStorage and download as
  `<clip>.seeds.json` (same format the desktop seeder + pipeline consume)

Deploy: `cd web && npx netlify-cli deploy --prod --dir .`

## Short clips vs. full games

- 20–40s clips in `data/`: run the pipeline directly as above.
- **Full games (automatic chunking)**: drop the large video into `data/full_games/`
  and run `run_chunker.bat` (or `python -m src.chunker --watch data/full_games`).
  The chunker detects scene cuts (camera moves) and splits at a max chunk length
  (default 120s), writing `data/chunks/<game>/chunk_XXX.mp4` plus a `manifest.json`
  with each chunk's absolute frame range. If you seed the full game once
  (`data/full_games/<game>.seeds.json`), per-chunk seed files are generated
  automatically with frame indices translated. Then analyze every chunk:

  ```bash
  for %c in (data\chunks\<game>\chunk_*.mp4) do python -m src.pipeline --video %c --seeds %~nc.seeds.json --out outputs\<game>_%~nc
  python -m src.game_summary --chunks data/chunks/<game> --out outputs/<game>_summary
  ```

  `game_summary` merges all chunk outputs into one game-level `stats.json`,
  `events.json` (absolute frames), shot chart and heatmap.
- For very long games, also set `processing.frame_stride` (e.g. 2) or run the
  pipeline on a Hugging Face GPU sandbox for speed.

## How it works

```
video ──> YOLO (E-BARD) detects ball/hoop/players/refs each frame
      ──> ByteTrack assigns stable ids to players and the ball
      ──> jersey colors cluster into 2 teams (your seeded player = team 0)
      ──> court homography maps pixels -> court feet (for shot chart + heatmap)
      ──> event state machine: possession -> shot -> make/miss -> rebound,
          possession change without shot = steal/turnover
      ──> stats + visualizations
```

## Turnover / possession tracking & human event tags

- Every possession is tracked in a ledger; a possession that ends with the other
  team gaining the ball **without a shot** is counted as a turnover and an
  `empty_possession` (the "had it, never shot, lost it" case). Stats include
  `possessions` and `empty_possessions` per team in `team_stats.csv` / `stats.json`.
- The seeder app has **quick event-tag buttons** (steal, traveling, double dribble,
  foul, made/missed shot, rebound, assist) that stamp the current frame with a label
  and team. Tags are merged into `events.json` (marked `human`), counted in
  `stats.json` `tags` (steal/traveling/double-dribble also count as turnovers), and
  can be exported as **training labels** via "Export training labels (JSONL)" —
  one `{video, frame, label, team}` per line, ready for future model fine-tuning.

## Known limitations

- Detection quality depends on the E-BARD model (trained on NBA broadcast
  footage); youth-league angles/lighting may need a lower `conf_threshold` or a
  few fine-tuned frames.
- Shot make/miss is geometric (ball through the rim cylinder while descending);
  it can be fooled by occlusion. Seeding the hoop helps.
- For long videos, camera cuts can break homography — recalibrate per scene or
  use scene-cut detection (see the HoopVision project for a reference).

## Test

```bash
python data/test_events.py        # validates event/stats logic on a scripted mock stream
python -m src.pipeline --video data/test_clip.mp4   # end-to-end smoke test
```
