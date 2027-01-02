# Multi-Sport Development Plan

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
- [x] Events: auto shots (goal / on_target / off_target) with xG, passes, duels (tackle/interception),
      possession % + possession by third (`src/soccer_events.py`, `compute_soccer_stats` in `src/stats.py`);
      fouls/cards/offsides/corners stay human tags from the sport config
- [x] Heatmap + shot chart on the soccer pitch (`FieldMapper`/`PITCH_LANDMARKS` in `src/field.py`,
      soccer results in `shot_chart`); pass network later

### Phase 3 — Baseball
- [ ] Diamond diagram (90ft bases, mound) in `src/field.py`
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
