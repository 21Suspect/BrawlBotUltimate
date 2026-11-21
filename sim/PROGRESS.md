# Brawl Ball simulator - progress log

Resume here after a restart. Keep this file current (small steps).

## Status
- [x] sim/data.py (game data loader, brawler specs) - all 111 brawlers build
- [x] sim/rules.py (constants with provenance, Brawl Ball mode rules)
- [x] sim/world.py (map, movement, projectiles, ball, goals, supers/gadgets generic, summons, areas, bushes, regen, respawn)
- [x] sim/observe.py (perception dict per player via src/camera.py, decide() -> actions, bot.py emulation) - round trip exact
- [x] sim/match.py run_match(); tools/sim_match.py (N matches, Wilson CI, stats, speed, --jobs)
- [x] sim/render.py + tools/sim_render.py (PNG frames / MP4 / single frame, --view = player 0 perception)
- first end-to-end run: v2 vs v1 Colt/Bull/Poco ~89 sim-s per wall-s per process (10 Hz decisions, 6 planners)
- [x] tests/test_sim.py 26 tests green (movement, walls, projectile range/speed, kick, goal/reset, respawn, regen, bushes,
      observe round trip, planners play, determinism)
- [x] wall destruction: PiercesEnvironment super projectiles, DestroysEnvironment areas, Normal charges (Bull), Jump charges (Primo)
- [x] sim/env.py BrawlBallEnv (dict or flat actions, 68-float obs vector + optional 4x15x15 grid, reward hooks)
- [x] speed: brawlers.find() memoised in the sim (difflib on every planner.decide = 65 % of v2 time) -> ~130 sim-s/wall-s/process
- [x] fidelity: spread/volleys/lob/pierce/bounce/boomerang/falloff, supers by data or profile kind, gadgets, summons, bushes, regen
- [x] sim/README.md (fidelity table)
- [x] tests 31 green (+ wall destruction, lob over walls, charge, turret spawn, env)
- [x] camera lead 0.7 tile (live replays)
- [x] final v2 vs v1 results (runs2) -> README 'First results'
- finding: ~97 % of kicks within 8 tiles of the goal are not aimed at the 3-tile goal mouth (both layers kick straight 'up');
  most goals are walked in; ~3 carrier deaths per side per match

## Design decisions
- World coordinates: tiles, x right 0..21, y down 0..33, tile (i, j) covers [i, i+1) x [j, j+1); grid row 0 = top.
  Team 0 = grid team 1 (bottom, spawns '1', respawns '6', attacks the top goal); team 1 = grid team 2 (top).
- 20 ticks/s (units.json). Deterministic: world has no hidden randomness; planners use the global `random`
  module, so match runners call random.seed(seed) before a match.
- Each player's view: team 1 sees the world rotated by 180 degrees (the game shows the local team at the bottom),
  so every decision layer always attacks screen-up (cfg attack=(0,-1)); actions are rotated back.
- Screen projection: src/camera.py homography (perspective, fitted on live frames), NOT the old TW/VY/FY
  constants (coordinator update Nov 19). Camera ground centre = controlled player, x fixed at field centre
  (21-tile field narrower than the ~28-34 tile view), y clamped to the field +- margin.
- Ball owner labels follow the perception (src/ball.py: 'me'|'mates'|'enemies'); NOTE planner/strategy test
  'mate'/'enemy' -> mismatch in the bot itself; observe has owner_labels='planner' to emulate the fixed bot.
- src/strategy.Strategy._walls caches the wall mask by id(terrain): observe keeps every terrain dict alive
  (cache keyed by quantised camera y) so ids are never reused for different content.

## Findings
- src/ball.py emits owner 'mates'/'enemies', planner/strategy test 'mate'/'enemy' (bot bug, reproduced; --owner-labels planner = fixed).
- brawlers.find() difflib on every planner.decide (65 % of v2 time) -> memoised in sim (observe._speedups).
- real replays (logs/replays, 51k frames): me.x 0.11..0.70 (median 0.50) -> camera x does not follow (as modelled);
  me.y median 0.538, 95 % 0.877 -> camera centre ~0.7 tile ahead of the player, clamp margin ~1.4 tiles -> CAM_LEAD=0.7 done
  (sim me.y 0.539 / 0.872 at the own goal).
- batch 1 (before CAM_LEAD, scratchpad runs1.txt): VP random .475, FL random .537, VP Trunk/Pierce/Colt .700, FL Jae-Yong/Bull/Piper .400,
  owner-labels planner VP .530 / FL .480; ~1 goal per match, 25-30 % draws.

## Next
- calibrate the estimates (regen, super-charge constant 4000, bush reveal distance, lob flight time, goal line) against live
  replays; perception noise model (dropouts, jitter, ball tracker errors) as an Observer option
- read data/game/rules.json / attacks.json / supers.json when the data agent writes them (rules._r hook exists; key names TBD)
