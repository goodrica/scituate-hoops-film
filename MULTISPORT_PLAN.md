# Multi-Sport Development Plan

Status: **all three sports are live in the master program** — `launcher.py` opens with
Basketball / Soccer / Baseball tabs, and `seeder_app.py --sport` / `pipeline --sport`
accept all three with per-sport configs in `configs/sports/`. The web app has a section
per sport: basketball on the home/stats/seeder pages, soccer and baseball on
`sport.html?sport=<sport>` (manifests built per sport by `data/build_web_manifest.py`).

Goal: one program ("Basketball Film Studio" icon) that supports **Basketball**,
**Soccer**, and **Baseball**, all working the same way: drop footage -> auto-chunk ->
seed in the GUI -> run pipeline -> stats + shot/field chart + heatmap + event log.

## Architecture (sport-driven)

```
basketball_film.bat  ->  launcher.py (sport picker)  ->  seeder_app.py --sport <sport>
                                                          ->  pipeline --config configs/sports/<sport>.yaml
                                                        ->  chunker / game_summary (sport-agnostic)
configs/sports/<sport>.yaml : labels, field geometry, landmarks, model weights, thresholds
src/court.py (basketball court) -> src/field.py (generic: court/field/rink drawing per sport)
```

## Phases

### Phase 1 — Launcher + sport configs (now)
- [x] `launcher.py`: startup screen with Basketball / Soccer / Baseball buttons
- [x] `configs/sports/{basketball,soccer,baseball}.yaml`: label sets, landmark lists, geometry
- [x] `seeder_app.py --sport` loads labels/landmarks from the sport config
- [x] Basketball pipeline unchanged (defaults to basketball config)

### Phase 2 — Soccer (staged 2026-12-17)
- [x] Field diagram (105x68m pitch, goals, boxes, arcs) in `src/field.py`
- [x] Detection: `izzicooki/yolo11-soccer-player-detection` (player, referee) + `acatorcini/yolov9-soccer-ball` (ball),
      merged in `src/detection.py` via `ball_weights`; goal is seed-anchored; class map per sport in config
- [x] Tabbed launcher (Basketball/Soccer/Baseball) — basketball path untouched (regression-tested)
- [x] `pipeline --sport soccer` reads `configs/sports/soccer.yaml`
- [ ] Verify on real broadcast soccer footage; tune conf/imgsz
- [ ] Events: shots on goal, goals, fouls, offsides (later), possession by third
- [ ] Heatmap on the soccer pitch; pass network later

### Phase 3 — Baseball
- [x] Diamond diagram (90ft bases, mound) in `src/field.py`
- [x] Separate web sections per sport: `web/sport.html?sport=<sport>` + nav links + home-page section
      cards; per-sport manifests `web/assets/<sport>/manifest.json` built from each sport's yaml
- [x] Baseball graphics in `src/baseball_viz.py`: full diamond diagram, hit heatmap over time
      (blue=early, red=late), estimated pitch chart (ball outside / strike down the middle /
      swinging strike, catcher's-eye strike zone), pitching stats card, and a "ball eye"
      tracking inset on the annotated video. Pipeline writes pitch_chart.png / hit_heatmap.png /
      pitching_stats.png for `--sport baseball`; web baseball section shows them per clip.
      Test: `python data/test_baseball_viz.py`
- [x] Estimated mph per pitch: ball flight segmented into pitch flights (60.5 ft mound-to-plate
      / flight time), mph labeled on each pitch-chart dot and avg/max mph on the stats card
- [ ] Detection: ball, players, umpire, bases; batter/pitcher roles from seeded positions
- [ ] Events: pitches (strikes/balls), hits, outs, errors, stolen bases
- [ ] Scoreboard reading (PARSeq OCR on the score bug) to align with innings

### Cross-cutting (shared, already built or cheap)
- [x] Auto-update via git pull in the launcher .bat
- [x] Auto-chunking of full games (sport-agnostic)
- [x] Human event tags -> JSONL training labels (sport-agnostic; labels come from sport config)
- [x] Netlify viewer per sport (add a sport tab/section)
- [ ] Per-sport HF model registry in configs; download-on-first-run like the E-BARD weights
- [ ] Jersey/kit OCR per sport (PARSeq) for player identity

## Notes
- Seeding stays per-video because venues differ (user requirement).
- The sport picker is the only UI change; everything downstream takes `--sport`.
