# BrawlBot roadmap

Goal: a bot that **sees reliably, reacts fast, and picks the right play for the situation**, while keeping the natural movement it has today. It should work on every map and colour style, and later in every game mode.

How we work: **measure first, then change, then measure again.** Every step below has a number that has to improve, checked with the tools in "How we measure".

---

## Where we are (2026-11-19)

### Baseline from your real games (`tools/replay_metrics.py`, 331 recordings, 237 min, 191 games)
| | before |
|---|---|
| Win rate (mostly lowest-trophy mode vs. in-game bots) | 59 % |
| Takedowns / deaths per game | 1.27 / 1.65 |
| Ball "jumps" between decisions (> 60 px) | 26 % of ticks |
| Action changes per second (flip-flopping) | 2.35 |
| Direction reversals per second | 1.2 |
| Stuck events per minute | 1.1 |
| Decisions per second | 13.4 |

### Phase 0 – measuring (done)
- `tools/replay_metrics.py`: the numbers above, for any time range (`--since`) or the last N games.
- `tests/labels/burst_detections.json`: 87 hand-checked detections (player / spawned object / false hit) from real frames.
- `tools/bench.py`: runs the old and new perception on the same ~3,500 recorded frames (`logs/burst`) and compares them.
- `tools/judge.py`: report per game: time per action, shots, wasted shots, estimated hit rate, reaction time, damage taken per action, latency. It flags bad moments with a timestamp and the nearest keyframe image.

### Phase 1 – tracking (done; needs a live test with the phone)
Offline result on 3,481 real frames (`tools/bench.py`):

| | old | new |
|---|---|---|
| Real players found (hand-checked) | 83 % | **86 %** |
| Fake "players" reported (HUD, spawns, menus) | 87 % | **27 %** |
| Ball jumps (> 60 px between frames) | 11.9 % | **4.6 %** |
| Ball teleports (A→B→A) | 0.16 / 100 frames | **0** |
| Ball known | 68 % | **81 %** (part of this is "held"/"predicted", flagged as such) |
| Identity swaps | 0.06 / 100 frames | **0.03** |
| Compute per frame | 27 ms | 29 ms |

What changed:
- **One perception step per frame** (`src/perception.py`). Before, characters and terrain/ball were analysed on different frames by two threads and merged without timestamps. Now everything comes from the same frame, stamped with the time the frame arrived. The bot decides as soon as a new frame is analysed, instead of on a fixed 70 ms timer.
- **World coordinates.** The camera follows the player, so screen positions include our own movement. The tracker now subtracts the camera shift, so enemy speeds are real speeds, and positions of enemies that went out of view no longer drift the wrong way.
- **Kalman filter + optimal assignment** per figure: steadier positions, real velocities (`vx`, `vy`), and fewer identity swaps.
- **Evidence for "is this really a figure?"** A real player has two outlined white text lines above the health bar (name + HP number). A spawned object (turret, Sirius shadow …) has only the number. HUD, scenery and menus have neither. Tracks need the HP number in most sightings, so things that aren't players stop being reported as players.
- **Spawns.** Our own spawns are no longer reported as teammates, so the bot won't pass to a Sirius shadow. Enemy spawns stay in the target list, flagged `spawn=True`.
- **HUD lock.** A track that stays at the same screen spot while the camera moves, and has no name above it, is a UI element. It's dropped and that spot is ignored for the rest of the match.
- **Enemy HP** is read from every health bar (`hp` 0..1).
- **Bushes** are detected (`terrain['bushes']`). An enemy that disappears into a bush is remembered for 4 s instead of 2. Colours per map style live in `src/palettes.json`; `tools/calibrate_colors.py` adds new ones (e.g. desert).
- **Ball tracker** (`src/ball.py`):
  - A single far-away false candidate can't steal the ball any more; switching to a far candidate needs 3 consistent frames.
  - A ball that disappears next to a figure follows that figure (`owner` = me / mate / enemy).
  - The chat-bubble button is no longer mistaken for the ball.
- **Logging.** Every decision tick now records:
  - figure ids, speeds, HP, confidence, spawn/bush flags
  - ball state and owner, camera shift
  - the decision's inputs (`ctx`: flee thresholds, who has the ball, outnumbered …)
  - shot type, and frame→decision latency

  Keyframes are saved every 3 s and at events (stuck, lost/dead) to `logs/replays/<game_id>/`.

### Phase 1b – ball tracking that is actually right (done offline)
Tip from the game: **a free ball always has two white arcs around it, whatever the map; a held ball has none.**
- `scene.arc_candidates`: finds the arcs whatever the ball's colour. It fits a circle to each white piece, rejects closed rings (scoreboard "0"s), full bubbles and effect rings (> 175° coverage), and needs a uniformly coloured ball inside.
- `ball.BallTracker`:
  - **free vs held** (`free`, `owner` = me/mate/enemy);
  - a new ball only starts from a free ball with arcs;
  - a ball without arcs is only accepted right where the ball is expected, or next to a holder;
  - it switches to a far-away candidate only if that candidate is a free ball.
- **Per-match learned ball look** (size, hue, brightness, shading) from sure sightings, so look-alike effects (pink orbs, brawler projectiles) are filtered out. It re-learns every match, so new map designs work automatically.
- Strategy: "carrying" = the ball is held by me. A free ball next to me is no longer mistaken for carrying.
- Ground truth: `tests/labels/ball_gt.json` (16 hand-checked frames, effects confirmed by the user). Bench results:

| | old | new |
|---|---|---|
| Visible ball found at the right spot | 9/11 | **10/11** |
| Ball "seen" where no ball is visible | 4/5 | **0/5** |
| Ball jumps | 11.8 % | **2.6 %** |

### Live learning loop (in the app)
- `tools/live.py`: reads perception, ball, bot decision and timing directly from the running app (control port `live`). `--watch 120 --save logs/live/x.jsonl` records it; `--summary` evaluates it. That's data straight from the bot, not a screen recording.
- `src/hardcases.py`: while playing, saves frame + data whenever the tracker is unsure (ball switch/lost/look-alike, UI-element drop, low-confidence figure, new spawn, plus one periodic sample) to `logs/dataset/<date>/`. These are the frames to label next and the training set for the Phase 4 model, so every match it plays makes the next version better.
- The app now finds whichever iPhone is plugged in (it used to be hard-coded to the developer's phone), and `BrawlBot.app` works from any folder.

### Research (Nov 19, 2026, two research agents; sources in the session log)
- **Vision model:** YOLO26 (Ultralytics, released Jan 2026) is the current production line; YOLO27 is announced but not released, so keep the pipeline model-agnostic. Recommended: YOLO26-n/s fine-tuned at 1024x480, CoreML export with INT8 weights, no NMS (YOLO26 is end-to-end), run on the Neural Engine via Apple Vision/CoreML (PyObjC). Ultralytics reports 6-8 ms on M4 at 640. Runner-up: RF-DETR (Apache-2.0, has a CoreML path, but slower on Apple). Ball: optional second pass on a full-resolution crop around the predicted ball. Tracking: keep our own identity logic (HP bar/name evidence) and use ByteTrack-style association only. Auto-labelling: YOLOE-26 with visual exemplar prompts; SAM 3 is too slow on the Mac. Pseudo-labels: keep the hand-checked frames as frozen validation, only use confident labels, retrain each round.
- **Decisions:** no off-the-shelf open game agent fits (NitroGen, Open-P2P and similar are pixel models trained on 8k-40k hours, for keyboard/mouse or controller). Best fit for our data: a small policy (~1-10M params, transformer over entity tokens + brawler embedding + ability-profile features), trained first by behaviour cloning, then conservative offline RL (IQL/CQL) on logged games with rewards (goals, takedowns, damage, deaths), then DAgger-style corrections; rules stay as hard constraints and fallback. LLMs only as a slow advisor (every few seconds) or offline (ability profiles), never in the control loop.
- **Terms of Service:** Supercell's terms prohibit bots/automation software and allow account bans. Both agents flagged it. Running the bot on a main account risks that account; a secondary account for live bot play is the safe option.

### Decision layer v2 (`src/planner.py`, default; `planner: v1` = old rules)
Plans with utilities + commitment (carry, get ball, escort, defend, fight target X, retreat, position), intercept-based lead aiming,
ammo model, strafing with randomised timing, team spacing, abilities from `src/ability_profiles.json` (aimed supers dragged from the
button). Offline on 25 min of recorded situations vs v1: plan switches 84 -> 72/min, reversals 38 -> 33/min, heading for a free ball
67 % -> 76 %; still to fix: low-HP pushes (5 % -> 10 %), remaining oscillation.

### Live findings (Nov 19) and fixes
- Lobby taken for a battle (green GRATIS/ONLINE badges = 'own player'): 30 % of live training frames were lobby frames. Fixed with the
  yellow SPIELEN-button veto (`scene.play_button`) + health-bar requirement; dataset builder skips such frames.
- "Shooting at nothing": 30 of 64 ball kicks happened while the ball was not at our feet (tracker attached a vanished ball to us). Fixed:
  'held by me' only within 0.9 tiles and when the ball is not flying; carry only when the ball is within 1.2 tiles.
- Tile size: block rows measure ~44 px on Volltrefferpark vs 47 px on Flipper (our constant: 47.8 px). Not yet changed – needs a
  proper per-map calibration (Phase 2 map model).

### Game data from the app (Nov 19) – `tools/extract_game_data.py` -> `data/game/`
Read straight from the app's data files (no code executed, no binary decompiled): all 111 brawlers (speed, hp, collision radius,
weapon/super skills with range, reload, ammo, damage, bullets, projectiles with speed/radius/lob/pierce), gadgets, star powers,
hypercharges, 1082 maps (114 Brawl Ball) as tile grids with spawns and goals, tile types, modes (Brawl Ball: respawn 7 s, golden goal,
carrier cannot attack), the ball (kick 8 tiles, super kick 12, 8.33 tiles/s, radius 0.4), 17k DE/EN UI texts. Units: 1 tile = 300 units,
20 logic ticks/s. `src/gamedata.py` serves these numbers; planner v2.3 uses them instead of estimates. An agent is completing attack
shapes, super/gadget/hypercharge parameters, status effects, global rules and sprites (`data/game/coverage.md`).

### Camera model (Nov 19) – `src/camera.py` + `src/camera.json`
Aligning detected walls with the real map grid (ECC homography on 30 live frames) showed the camera has perspective: a tile is
43.4 x 33.5 px near the top, 46.4 x 38.3 px in the middle, 49.4 x 43.5 px near the bottom (the old constants assumed 47.8 x 38.2 px
everywhere -> distances upwards underestimated by up to ~14 %, the "fires just before range" bug). All screen<->tile conversions
(`strategy.tile_vec`, wall checks, scene distances, ball holder radius, planner velocities) now go through the camera model.
Next: per-frame map localization (camera position on the known grid -> absolute position, both goals, off-screen walls, bushes).

### Local simulator (in progress) – `sim/`
Our own 2D Brawl Ball simulation from the extracted data (real maps, speeds, ranges, projectiles, ball rules, respawns) with an
observation adapter that produces exactly the tracker's state format, so the same planner/policy runs in the sim and on the phone.
Uses: thousands of A/B matches between decision versions (`tools/sim_match.py`), training a learned policy (imitation + self-play RL)
far faster than real time, perfectly labelled data.

### Known blocker: game language
The menu automation (`navigator.py`, result reader, death counter) reads **German** UI text. On an English client it can't pick brawlers or modes or leave result screens. Options: switch the game to German, or add English (and later language-independent) matching.

Phase 1 hasn't been run live yet. **First thing with the phone connected:** play ~10 games, then run `tools/replay_metrics.py --since <today>` and `tools/judge.py --last 10 --summary` and compare with the baseline.

---

## Phase 2 – knowing the map (world model)
Today the bot only knows what's on screen. Brawl Ball maps are fixed, so:
1. **Map mosaic.** Stitch the full map once from a recorded match, using the camera shift we already measure plus an image match to correct drift. Save the walls, bushes, goals and spawn points.
2. **Localisation.** Each frame, match the visible area against the mosaic to get our absolute position. Then the goals are known exactly, walls hidden under name tags or off-screen are known, and A* paths cover the whole map. This removes most stuck loops.
3. **Map recognition** from the intro screen (OCR of the map name), so the right mosaic is loaded automatically.
4. **Colour robustness.** One palette per map style now (`palettes.json`); the learned detector replaces it in Phase 4.

Done when: stuck events < 0.3/min, and "ball holen" (getting the ball) without a valid path is gone.

## Phase 3 – smarter decisions, same natural feel
The current strategy is a long if/elif chain on hard thresholds, so it flip-flops and mostly rushes in. Replace it with:
1. **Scoring with commitment.** Each candidate plan (attack target X, get ball, carry, pass, escort, defend, retreat, heal up, ambush from a bush) gets a score from the situation. The plan we're doing gets a bonus and a minimum duration, which removes flip-flopping without making the bot stiff. The existing turn-rate limit stays, because that's what makes movement look natural.
2. **Prediction everywhere.**
   - Own speed from `brawlers.json` (tiles/s), checked against measured world motion.
   - Enemy velocities now come from the Kalman filter.
   - **Lead aiming:** solve where the enemy will be when the projectile arrives (projectile speed per brawler), then aim manually. Also fix the move/aim direction mismatch (`move` uses a world vector, `shoot` uses `y*VY`).
   - Compensate the measured latency: act on where things will be ~80 ms from now, not where they were.
3. **Dodging.**
   - Detect enemy projectiles (colour + motion between frames) and their direction.
   - Strafe perpendicular to incoming shots.
   - Don't walk in straight lines inside enemy range; vary timing so it doesn't look robotic.
4. **Team awareness.**
   - Keep spacing with teammates.
   - Don't stack on the same target unless it's low HP.
   - Escort the carrier on the open side; pass when the lane is free (kick distance is a fixed game value, which still needs measuring).
   - Retreat towards teammates, not just away.
5. **Resource awareness.**
   - Ammo: read the 3 ammo segments under our name; don't empty the ammo at max range.
   - Target choice: focus low-HP enemies.
   - Supers by type (damage / dash / heal / shield / spawn, from the brawler descriptions); hypercharge only when actually charged.
6. **Retreat logic** that uses HP, enemy count, enemy HP and how close the nearest bush/teammate is, not just "safety < x".

Done when (`tools/judge.py --summary` over 30+ games):
- flip_flop < 1/min
- low_hp_push < 0.2/min
- carry_into_enemy < 0.2/min
- wasted shots < 10 %
- estimated hit rate > 50 %
- reaction time < 0.25 s
- deaths per game down 30 % vs. baseline

## Phase 4 – a small local vision model
Hand-tuned colour thresholds break with every new map palette, skin and effect. A small detector learns what a "bush", "player", "ball" or "projectile" looks like, whatever the colour.
- **Model:** a nano-size real-time detector that exports to CoreML so it runs on the Mac's Neural Engine. Current candidates:
  - **YOLO26-n** (Ultralytics; NMS-free; easy CoreML export; AGPL-3.0, fine for a private project).
  - **RF-DETR-Nano** (Apache-2.0; strong accuracy at small size).
  - **D-FINE-N** as a third option.

  Pick by measuring them on our own frames on this Mac. There are no public CoreML latency numbers, so we have to benchmark ourselves. Budget: ≤ 6 ms per frame at ~640 px.
- **Classes:** me, teammate, enemy (and their health-bar boxes), spawned object, ball, projectile, bush, wall/block, goal, gas/zone, power cube. Optionally a segmentation head for bushes/walls.
- **Data without hand-labelling everything:**
  1. Auto-label recorded frames with the classic pipeline (it's good enough now to bootstrap).
  2. Fix the mistakes with a quick review tool (like the label sheets used for `burst_detections.json`).
  3. Train, then use the model to label more and review only low-confidence frames (active learning).
  4. Record frames on every map and colour style (desert, snow, …).
- **Safety:** keep the classic detectors as a cross-check; `tools/bench.py` must show the model beats them before it's switched on.

## Phase 5 – a learned decision model
- **Not an LLM in the real-time loop.** Too slow and not the right tool for 30 decisions per second.
- **Imitation learning (behaviour cloning) on structured state.** The input is the perception output (a list of entities with position, velocity, HP, team, plus terrain around us, ball state, score and time), over the last ~1 s. The output is the move direction, attack (none / auto / aimed direction), super and gadget. A small transformer or MLP (~1–3 M parameters) runs in about 1 ms.
- **Demonstrations from your own play.** Mirror the phone while you play. The on-screen joysticks show which way you're moving and aiming, so the actions can be read from the video itself, without extra instrumentation. Every game you play becomes training data.
- **Known pitfalls:**
  - Behaviour cloning tends to just copy its own previous action. Fix: train on state without the previous action, and add noise.
  - It drifts into situations it never saw. Fix: you take over when it goes wrong, and those corrections become new training data (DAgger).
- **Rules stay as guard rails:** never kick the ball at enemies, flee at critical HP, respect walls.
- **Later:** offline reinforcement learning on the logged games, with rewards from goals, takedowns, damage and deaths, which `judge.py` already extracts.
- **Optional:** a small local LLM as a "coach" between matches. It reads the judge reports and adjusts strategy weights or picks a game plan per mode/map. Not needed for the core.

## Phase 6 – more game modes
- Shared perception plus world model; one **objective module** per mode (Gem Grab, Knockout, Heist, Bounty, Hot Zone, Showdown) with its own scoring terms in the Phase 3 planner (or its own head in the Phase 5 model).
- Mode and map recognition from the intro screen; mode-specific HUD readers (gem counter, zone %, safe HP …).

---

## How we measure
| Tool | What for |
|---|---|
| `.venv/bin/python tools/bench.py` | Perception, old vs. new, on recorded frames (no phone) |
| `.venv/bin/python tools/replay_metrics.py --since 20261119` | Behaviour and game results from real games |
| `.venv/bin/python tools/judge.py --last 10 --summary` | Good/bad moments per minute over many games |
| `.venv/bin/python tools/judge.py` | Detailed report of the last game, with timestamps and keyframes |
| `.venv/bin/python tools/replay.py <replay>` | Re-run the strategy on a recording (offline A/B) |
| `.venv/bin/python -m unittest discover -s tests -t .` | Tests (3 OCR score tests fail on this Mac already before these changes) |

A/B rule: ≥ 30 games per version, same mode and trophy range. Win rate alone is too noisy, so compare the judge flags and K/D too.

## Needs the phone
1. Live smoke test of Phase 1 (does the overlay look right, is the bot at least as good as before?).
2. ~10 games for the new baseline with the richer logs.
3. Bursts on other maps/colour styles, plus `tools/calibrate_colors.py` for their bushes.
4. Measure kick distance, projectile speeds, and real frame→touch latency.
5. Later: record your own games as demonstrations for Phase 5.

## Game data in the bot (Nov 19, afternoon)
- **Map localization** (`src/maploc.py`, `perception._localize`): the game's map grids (data/game/maps.json, 1082 maps, all modes; tile
  rules from tiles.json) are matched against the detected walls (top-down via the camera model, both orientations). Identification runs in a
  background thread over the current mode's maps (~2 s, right map on every recorded match, clear margin) or checks the map name read in
  the lobby (`navigator.lobby_map`, a few ms). Per frame (~3 ms): our map position, both goal mouths (`goal_vec`, `own_goal_vec`), every
  wall incl. invisible border tiles merged into the steering/A* walls, bush tiles merged into the bush mask, figures inside walls dropped.
  Feet vs grid offset measured: 0 (no violations within -0.4..0 tiles).
- **Ball physics on the grid**: `MapLocalizer.kick_path` simulates kicks with wall bounces (ball Bouncing=true, radius 0.4, 8 tiles + roll).
  Planner: goal shots incl. bank shots, kick/clear lanes scored by where the ball comes to rest (no more kicks into walls that bounce back),
  carry to the goal mouth around walls, defend between carrier and OUR goal, retreat towards our goal. Sim: +11.5 points on Volltrefferpark.
- **Brawler kits** (`src/kit.py`): attack kind/aim, super kind (dash/jump over walls/heal/spawn/shield...), both gadgets with category and real
  cooldown, from attacks/supers/gadgets_params.json; merged into `planner.profile` (hand notes kept where they agree). Equipped gadget: cfg
  'gadget' (1/2/name) or an 'unknown' policy (use in a real fight). Fixes e.g. Colt SPEEDLOADER (aimed shots, not a self buff).
- **Rules**: respawn per mode (rules.json) + death detection (player vanished with an almost empty bar) -> numbers advantage; regen: step back
  when hurt and unthreatened (sim: fewer deaths). Low-HP bars (< 35 %) are detected now (found by the visual sim; 7/8 checked crops real).
- **English client**: navigator matches German words AND their English texts from the game's own tables (ui_strings.json).
- **Original vs new**: `tools/original.py` loads the friend's untouched code (commit afdf77d = 'BrawlBotUltimate 2.zip') next to the new
  one: `tools/bench.py --pipes orig,model` (eyes), sim layer `orig` (decisions), bot cfg `ab: true` alternates new / original per live game.
- 3D agent: FLA2 decoded (tools/models3d), synthetic data and visual sim with original stand-in figures (real character/map art is not
  reproduced); training data realism comes from real recorded frames (logs/trainset).
