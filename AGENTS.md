# AGENTS.md – handoff for the next coding agent

Brawl Stars bot (Brawl Ball first): an iPhone is mirrored over USB (pymobiledevice3), the app sees the screen (classic CV + a YOLO26
model on the Neural Engine via CoreML), decides (planner) and sends touches. macOS + Apple Silicon only. Read `README.md` and
`ROADMAP.md` (full history, measurements, design decisions) before changing things.

## State (Nov 20 2026)
- Branch `tracking-v2`, **lots of uncommitted work** on top of commit `afdf77d` (= the friend's original version). Commit it first
  (`git add -A && git commit`) so you have a baseline.
- Tests: `.venv/bin/python -m unittest discover -s tests -q` → 326 tests, **3 known failures** (score OCR: test_one_nil, test_two_nil,
  test_score_read_and_used_as_lead). Anything else failing is new.
- The last fixes (joystick re-press, intro-screen guard, brawler-by-super-name, Pierce ammo colour, new aim) passed tests but were
  **not yet verified live**. First live run should confirm them (see "Live testing").

## Setup (fresh Mac)
Virtualenvs are NOT in the zip (machine-specific). Recreate:
```
python3.14 -m venv .venv && .venv/bin/pip install -r requirements.lock.txt      # app, tests, sim
```
Optional: `.venv-ml` (Python 3.13, torch + ultralytics) for training (`tools/train_detector.py`), `.venv-export` (torch 2.7.1,
coremltools 9.0, numpy<2.3) for CoreML export. `models/brawl_det.mlpackage` is included (current detector).
- `src/iphone_udid.txt` is not included: the UDID is auto-detected (or set env `IPHONE_UDID`).
- `settings.json` (bot panel settings) is created on first start; `settings.example.json` is the template.
- Slim handoff: `logs/` (recordings, trainset frames), `datasets/` and training runs are NOT included – only the trained detector
  (`models/brawl_det.mlpackage` + `runs/detect/brawl/weights/best.pt`) and the base model `yolo26n.pt`. Tools that read
  `logs/burst`, `logs/replays`, `tests/labels` benchmarks need new recordings (play a few games; the app records automatically).
- Game data: `data/game/*.json` (maps, attacks, supers, gadgets, rules, ui strings) is needed at runtime. It was extracted from the
  user's own IPA with `tools/extract_game_data.py`; bulky asset folders (sprites, 3D models, raw) were left out – re-extract from your
  own copy of the game if needed. `data/orig/` = the original code (`tools/original.py` recreates it via `git archive afdf77d`).

## Run
- App: `BrawlBot.app` or `cd src && .venv/bin/python viewer.py` (logs to `logs/app.log`). Game language: German (English menus are
  supported via data/game/ui_strings.json but less tested).
- Control the running app: `.venv/bin/python src/control.py '{"cmd": "live"}'` (snapshot of what it sees/decides), `{"cmd":"bot","on":true,"cfg":{...}}`,
  `{"cmd":"shot","path":"..."}` (save current frame). Don't restart the app while `nav_busy` is true (keyboard can get stuck).
- Live watcher (events: START/END/NO-START/IDLE/STUCK/LOST-ME with screenshots in logs/live/): `.venv/bin/python -u tools/watch.py`.
  Note: starting the app from a background shell you later kill also kills the app – start it detached (`nohup ... & disown`) in a
  command that exits.

## Architecture (src/)
- `perception.py` one pipeline per frame: motion, `tracker.py` (WorldTracker: Kalman, world coords, evidence), `detector.py` (YOLO),
  `ball.py`, `scene.py`, `maploc.py` (identifies the map from data/game/maps.json and localizes on its grid: goals, all walls, bushes).
- `planner.py` (v3.1, default decision layer): utilities (carry/get_ball/escort/defend/fight/retreat/regen/position), kick paths with
  wall bounces on the grid, goal shots, `aim.py` (lead 70 %, hit-chance gate, online calibration → logs/aim_calib.json), `kit.py`
  (brawler kits from game data). `strategy.py` = older v1.
- `bot.py` main loop (menus via `navigator.py`, A/B mode `cfg ab:true` alternates v2 / original), `controls.py` touches.
- `camera.py`/`camera.json`: exact screen↔ground homography (tiles). Use it for any distance.
- `sim/` headless Brawl Ball simulator from the game data; `tools/sim_match.py --blue v2m --red orig ...` for A/B (layers: v2, v2m =
  with map info, v1, orig = untouched original; flags `-nokit -norules -oldaim`).
- Benchmarks: `tools/bench.py --pipes orig,model` (vision on recorded frames), `tools/ab_report.py --since <YYYYMMDD-HHMM>` (live games).

## Measured so far
- Vision vs original (3,481 real frames): fake players 13/15 → 1/15, phantom ball 4/5 → 0/5, ball jitter 12 % → 2 %, finds itself 88 → 93 %.
- Sim (1,000 matches, 4 maps): new beats original ~95 % of decided matches (sim flatters the new planner – it was tuned there).
- Live Nov 19 A/B: new 6W/1L, original 3W/1L; new gets stuck about half as often and hits more shots (41–48 % vs 33 %).

## Open problems / next steps
1. Verify the latest fixes live: kickoff movement (joystick re-press + intro guard), Pierce battle start, brawler identity.
2. Aim: live hit rate 22–34 %; the hit model (aim.py, fitted on line projectiles) fits throwers/special attacks (Mina, Juju) badly.
   Calibrate per attack type; consider a throw-distance check from the aim indicator.
3. User feedback: Trunk/tanks and general "feel" (plan flip-flops ~11–14/min) – reduce twitchy plan switching.
4. Score OCR (the 3 failing tests); lobby map hint check runs too early (harmless, full search succeeds).
5. Training round 2 for the detector from reviewed real frames (logs/trainset), projectile/effect classes.
Keep the user in English; comments in English; use the simulator + live watcher to measure every change.
