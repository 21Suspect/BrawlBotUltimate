# Brawl Ball simulator (sim/)

A local, deterministic 2D Brawl Ball match built from the extracted game data (`data/game/`, see its README). No networking, no game
code: our own simulation to evaluate and later train the bot's decision layer far faster than real time.

```
.venv/bin/python tools/sim_match.py --blue v2 --red v1 --map Volltrefferpark --brawlers random --n 200 --jobs 8
.venv/bin/python tools/sim_match.py --blue v2 --red v1 --brawlers "Trunk,Pierce,Colt" --map Flipperträume --n 100 --jobs 8
.venv/bin/python tools/sim_render.py --blue v2 --red v1 --brawlers "Colt,Bull,Poco" --seed 3 --out runs/sim.mp4 --view
.venv/bin/python -m unittest tests.test_sim -v
```

| file | content |
|---|---|
| `data.py` | loads `data/game/*.json`, builds `BrawlerSpec` (hp, speed, radius, weapon/super/gadget `AttackSpec` with `ProjSpec`/`AreaSpec`/`SummonSpec`) for all 111 brawlers; Brawl Ball maps by id or EN/DE name |
| `rules.py` | every global constant with its source (exact from data / estimate), goal test, win/draw rule |
| `world.py` | `World`: map grid (tile flags from `tiles.json`), movement with circle-vs-tile collision and sliding, attacks (volleys, spread, projectiles, lobs, melee, charges), supers/gadgets, summons, areas, damage, super charge, regen, respawn, bush visibility, the ball, goals and kickoffs |
| `observe.py` | `Observer`: world -> the bot's perception dict for one player (screen fractions through `src/camera.py`); `Controller`: runs `src/planner.Planner` (v2) or `src/strategy.Strategy` (v1) **unchanged** and turns `decide()` output into world actions like `src/bot.py` does |
| `match.py` | `run_match()`: one match between two decision layers -> winner, score, per-side stats, speed |
| `env.py` | `BrawlBallEnv`: multi-agent `reset(seed)` / `step(actions) -> obs, rewards, done, info`, 68-float observation vector (+ optional egocentric 4x15x15 tile grid), reward hooks |
| `render.py` | OpenCV top-down frame (and the perception 'screen' of a player) |

## Coordinates and frames

* World: tiles, x right 0..21, y down 0..33, grid row 0 = top; tile (i, j) covers [i, i+1) x [j, j+1). 20 ticks/s.
* Team 0 = grid team 1: spawns `1`, respawns `6` (own goal pocket, bottom), attacks the top goal. Team 1 the other way round.
* Each player's **view** is that of the game: the local team is always at the bottom, so team 1 sees the world rotated by 180 degrees.
  Every decision layer therefore always attacks screen-up (`cfg attack=(0, -1)`); `Controller` rotates its vectors back.
* Screen: `src/camera.py` homography (perspective, fitted on live frames; ground tiles relative to the point under the screen centre ->
  screen fractions of the 1448x664 frame). The old `TW/VY/FY` constants are not used. Camera ground centre = the controlled player,
  x fixed at the field centre (the 21-tile field is narrower than the 28-34 tiles the view shows), y = player y - `CAM_LEAD` (0.7 tile
  ahead), clamped so the view ends at most `CAM_MARGIN` = 1.5 tiles beyond the field ends. Checked against 51k live frames in
  `logs/replays`: me.x spreads 0.11..0.70 (camera does not follow sideways), me.y median 0.538 (sim 0.539), 95 % quantile 0.877 at
  the own goal (sim 0.872). `res['cam']` = the perception's summed background shift (pixels), linearised at the
  screen centre, so the planner's world-memory (`last_ball_w`, bumps) works.

## What the decision layer gets (observe.Observer.perceive)

`dict(battle=True, me=dict(x, y, rx, ry, bar_x, bar_y, vx, vy), mates=[...], enemies=[...], ball=dict(x, y, r, vx, vy, state, owner, free),
hp, terrain=dict(walls=[polygons], drums=[], bushes=mask, bush_polys, map), safety, cam, t, dist, spawns, screen='battle')`

* figures: feet point projected through the camera; `rx/ry/bar_x/bar_y` with the tracker's geometry (tracker.py RX/RY/FEET_DY,
  BAR_STD_W, ME_BAR_W); velocities = world velocity mapped to screen fractions per second at the figure (inverse of
  `planner._tiles_per_s`); enemies with `hp, id, spawn (summons), stale, in_bush, shield (spawn protection), conf=1`; at most 2 mates and
  3 enemies, only on screen; enemies the team cannot see (bush) are left out; lost enemies stay `stale=True` for 2 s at the predicted
  position (tracker MEMORY_S/PREDICT_S/STALE_TAU).
* ball: on screen only; `state='held'` + `owner` when someone carries it, else `'seen'`, `free=True`; `r` in pixels.
  **Owner labels**: the perception (`src/ball.py`) emits `'me' | 'mates' | 'enemies'`, but `src/planner.py` and `src/strategy.py` test
  `owner in ('mate', 'enemy')` - so in the real bot a ball held by a mate/enemy is never recognised through the owner field.
  The sim reproduces the perception (`owner_labels='perception'`, default); `owner_labels='planner'` (`--owner-labels planner`) emits
  the labels the planner expects, i.e. emulates the fixed bot.
* terrain: `walls='all'` (default) = every movement-blocking tile (incl. invisible `J`, water) plus the field border as polygons;
  `walls='visible'` = only tiles drawn in the game (closer to the colour-based wall detector). `bushes` = 362x166 mask like
  `scene.find_bushes` (off in `run_match` for speed: the decision layers do not read it).
* `safety` = `scene.safety` formula over true distances, smoothed 0.6/0.4 like `perception.py`.

## Decision layer adapter (observe.Controller = src/bot.py around decide())

* decisions every `decide_every` ticks (default 2 = 10 Hz, players staggered), actions take effect `latency_ticks` later (default 2 = 100 ms).
* move: the joystick holds the last decided direction; `None` = stop.
* shoot: at most one shot touch per 0.45 s; `aim_mode='auto'` (or v1 near_d rule) and not carrying/passing -> auto-aim tap, else the
  aimed vector; `note_shot()` after every sent shot (the bot cannot know whether ammo was left, the world ignores dry fire).
* abilities: v2 `out['use']` with bot._use_planned (1 s gap per button, hyper 11 s, aimed vectors or taps); v1 `out['ability']` with
  bot._use_abilities ordering/gaps. 'Ready' = super charged / gadget charges and cooldown (exact in the sim; the bot reads button colours).
  Super while carrying = super kick. Hypercharge is not simulated (button = no-op).
* stuck: bot._check_stuck (2.5 s of commands, < 1 tile of motion, consistent direction) -> `start_escape()`.
* sim-only speed-up: `src/brawlers.find()` is memoised (pure function; it ran a difflib fuzzy match over 111 keys in every
  `Planner.decide()` = 65 % of a decision - worth caching in src too).

## Fidelity table

| aspect | status | source / value |
|---|---|---|
| tick rate, units | exact | 20 ticks/s, 1 tile = 300 units (`units.json`) |
| map grids, spawns, respawns, goal geometry | exact | `brawl_ball.json` (114 maps, by id or EN/DE name) |
| tile flags (blocks movement / projectiles, bush, water, destructible, invisible) | exact | `tiles.json` |
| brawler speed, hp (power 11 = 2x), collision radius | exact | `characters.json`; `power=` scales +10 %/level |
| weapon range, reload, ammo (3), damage, bullets per attack, volleys (ActiveTime / MsBetweenAttacks) | exact | `skills.json` (Colt 6 bullets, Rico 5, Pam 9, Darryl 2x5) |
| spread | data, interpretation est | raw `Spread` used as the total cone angle in degrees, bullets evenly spaced |
| projectile speed, radius, pierce (characters / walls), bounce, boomerang, damage falloff, pushback | exact | `projectiles.json`; missing radius -> 0.1 tile (est) |
| lobs (Indirect) | partly est | fly over walls to the aimed spot; flight time = distance / speed clamped to 0.45..1.1 s (est) |
| explosions / puddles / slow areas | data + est | `area_effects.json` radius/time/damage/DestroysEnvironment; DoT ticks every 0.5 s (est); slow = -30 % (est) |
| melee weapons without projectiles (Trunk) | est | instant hit in a 90 degree cone within range |
| charges (Bull, Primo, Darryl, Mortis' attack, ...) | data + est | charge speed/range/damage/pushback from `skills.json`; Normal breaks walls in front, Jump flies over walls and breaks walls at the landing spot (est); hits enemies within 0.9 tile of the path |
| supers with projectiles (Colt, Shelly, Brock, Spike, ...) | exact data | super skill projectiles/damage/volleys; PiercesEnvironment supers destroy destructible tiles they pass |
| supers without usable skill data | est | by `src/ability_profiles.json` kind: heal (30 % max hp, team within 4 tiles), shield (-30 % damage 3 s), buff (+20 % speed 3 s, +1 ammo), dash (12 tiles/s), knockback/pull (2 tiles, 0.5 s stun), debuff/area control (radius-2 area, slow), damage (radius-2 burst, 2x weapon damage), spawn (summon from data or generic turret), mode_switch/other = no-op |
| supers without damage value (Pierce) | est | 1.5x weapon damage |
| summons (turrets, bear, heal station, Tick head) | data + est | hp, range, attack interval, damage, projectile, speed from raw `characters.json`; one per kind per owner; heal station 6 % max hp/s (est) |
| gadgets | data + est | first gadget of the brawler (`gadgets.json` skill/cooldown, default 10 s), 3 uses per match (est), half-strength generic effects |
| super charge | data + est | per hit: power-1 damage (`DamageForUlti` if set) x `UltiChargeMul` (super hits: `UltiChargeUltiMul`) / 100 / **4000** - the full-bar constant is code-side (est; Colt then needs ~12 bullets) |
| spawn protection | exact | `SpawnProtection` 60 ticks = 3 s, cancelled by attacking / gadget |
| regeneration | est | after 3 s without attacking or taking damage: 13 % of max hp per second (code constants, not in the tables) |
| bush visibility | est | enemy in a bush invisible to a team unless one of its brawlers is within 2 tiles, it attacked (1 s) or was hit (0.5 s); ball carriers always visible; off-screen figures are not reported |
| respawn | exact | 7 s (`mode.respawn_seconds`) at the team's respawn points |
| ball | exact + est | radius 0.4, kick 8 tiles, super kick 12, 8.33 tiles/s (exact); pickup on touch (radius sum), kicker cannot re-catch for 0.5 s, kick cooldown 0.25 s (exact), bounces off projectile-blocking tiles, rolls out ~0.5 tile after the range (est), dropped where the carrier dies |
| carrier rules | exact | attack = kick, super = super kick (`allow_attack_while_carrying: false`) |
| goal | est geometry | ball centre 0.5 tile past the goal-mouth row inside the pocket columns (`goals` in `brawl_ball.json`); carrying the ball in scores too; own goals count for the opponent |
| kickoff | est | after a goal 3 s pause (match clock stopped), everybody back to the spawns with full hp/ammo (super charge kept), ball to the centre, summons/projectiles cleared |
| match end | data + est | 2 goals win (exact); 2:30 regulation (brief), then golden-goal overtime up to `BattleTicks` = 210 s (interpretation est), then draw |
| destructible walls | data + est | broken by DestroysEnvironment areas, PiercesEnvironment super projectiles, charges; they stay broken for the match |
| not simulated | - | hypercharge, star powers, gears, overtime field changes, Brawl Ball respawn delays other than 7 s, status effects beyond slow/stun/shield, brawler-specific mechanics (Pierce shells, Jae-Yong modes, transformations), perception noise / missed detections |

## Determinism

`World` has no hidden randomness. The decision layers use the global `random` module (planner strafe timing), so `run_match` and
`BrawlBallEnv.reset` call `random.seed(seed)`; the same seed gives the same match (tested).

## First results (Nov 19 2026, v2 = planner v2.2, v1 = strategy; 10 Hz decisions, 100 ms latency, sides alternate)

| map | brawlers | n | v2 wins / v1 wins / draws | v2 score rate (draw = 0.5), 95 % CI |
|---|---|---|---|---|
| Volltrefferpark | random (each team its own 3) | 200 | 75 / 71 / 54 | 0.510 (0.441 .. 0.578) |
| Flipperträume | random | 200 | 65 / 66 / 69 | 0.497 (0.429 .. 0.566) |
| Volltrefferpark | Trunk, Pierce, Colt (both teams) | 100 | 56 / 29 / 15 | **0.635 (0.537 .. 0.723)** |
| Flipperträume | Jae-Yong, Bull, Piper (both teams) | 100 | 29 / 52 / 19 | **0.385 (0.296 .. 0.483)** |
| Volltrefferpark | Colt, Bull, Poco (both teams) | 100 | 43 / 44 / 13 | 0.495 (0.399 .. 0.591) |
| Volltrefferpark | random, `--owner-labels planner` | 200 | 69 / 65 / 66 | 0.510 (0.441 .. 0.578) |
| Volltrefferpark | v2 vs v2, random mirror (side-bias check) | 100 | 33 / 32 / 35 | 0.505 (0.409 .. 0.601) |

* Overall v2 and v1 are even; the brawler set decides (v2 better with Trunk/Pierce/Colt, worse with Jae-Yong/Bull/Piper).
* Both layers rarely score: ~1 goal per match, 25-35 % draws, most matches run to time. ~97 % of kicks within 8 tiles of the goal
  are not aimed at the 3-tile goal mouth (both kick straight 'up' = the attack direction), so most goals are walked in.
* About 17 takedowns per side per match (~6 deaths per player in 2:30) - the bots fight constantly; about 3 ball carriers die per side.
* v1 kicks/passes about twice as often as v2. With `--owner-labels planner` (labels the planner understands) v1 gets markedly more
  takedowns (21.6 vs 15.7) but the overall result does not change.
* Speed: 121-130 sim-s per wall-s in one process with 6 planners deciding at 10 Hz (~5200 decisions/s); ~1000-1150 sim-s per wall-s
  with `--jobs 14` (200 matches in ~30 s).
