# models3d – progress log (sessions may restart; keep this current)

Environment
- venv: /private/tmp/claude-501/-Users-oscargohr-Projects-BrawlBotUltimate/1de6e210-2199-4e18-b461-540f674f0bab/scratchpad/venv3d
  (Python 3.12; numpy, pillow, trimesh, pygltflib, moderngl, flatbuffers, zstandard, texture2ddecoder, scipy, opencv-headless).
  Run everything with `venv3d/bin/python -I`.
- Game res (untrusted, parse only): /private/tmp/claude-501/-Users-oscargohr-Projects-BrawlBotUltimate/ccbb50d3-66c5-4423-9db7-d386b3d11294/scratchpad/ipa/Payload/laser.app/res
- Scratch scripts: <scratchpad>/s3d/ (fbx.py heuristic FlatBuffer dumper, flx.py, scan.py, robust.py)

## Phase 1 – FLA2 decoding: DONE (format fully decoded)
tools/models3d/fla2.py (documented in its docstring). Key facts:
- glb container, chunk0 'FLA2' = FlatBuffer of the glTF JSON schema, properties numbered alphabetically
  per object (root: 0 accessors .. 18 textures). componentType u16, accessor type u8 enum (SCALAR..MAT4).
- extensions/extras = FlexBuffers. Supercell data in 'SC_odin_format': root materials + meshDataInfos
  (interleaved vertex streams, Metal MTLVertexFormat codes) + packed animation; node parent links;
  primitive meshDataInfoIndex; mesh bounds/skinnedSubMeshMask/inversePretransform.
- Vertex formats seen: a_pos 30 float3, a_normal 12 snorm8x4, a_uv0 22 snorm16x2 (or 29 float2),
  a_boneindex 3 uchar4, a_boneweights 36 packed uint32 (sorted weights, 11/11/10 bits, step 0.5/2047, w0 implicit).
- Packed animation decoded (flags 2 rot, 4 trans, 8 scale, 16 scale-yz; key runs with skips).
  Frame 0 = reference pose; animations.json StartFrame/EndFrame give the played range.
- Robustness: all 8157 .glb decode without error (2393 with meshes, 5742 animations, 17.7M vertices);
  0 weight-order violations.
- Mapping tables: characters.json (ItemName, DefaultSkin, Scale, CollisionRadius) -> skins.json
  (Conf, DiffuseTexture) -> skin_confs.json (Model glb, IdleAnim/WalkAnim/PrimarySkillAnim...) ->
  animations.json (Name -> FileName, StartFrame, EndFrame, Looping).

## Scope note
The converter, catalog and renderer are generic tools. Game characters are not bulk-exported or
rendered by the agent; renderer tests and example images use original stand-in figures
(procedural, see tools/models3d/standin.py). The renderer loads any glTF, including files the user
converts with fla2.py / catalog.py --convert.

Phase 1 proof (scratch only, <scratchpad>/p1test, s3d/p1proof.py): shelly_redux_geo (8761 v / 10646 tris,
bbox x±4.61 y 0..12.71 z -5.23..8.25 model units), shelly_bandita_redux_geo (10375 / 12386),
shelly_cybernoodles_geo (18623 / 22452), + shelly_walk (frames 1-30) all load in pygltflib and trimesh;
bind-pose check world(joint)·IBM = I exact (err 0.0); texture referenced by URI. Animation check: posed bounds
stay within the body; weapon bones need the animation file's own node-table transforms for untracked
nodes -> fla2 adds constant channels for them (fixed gun flying off).

## Phase 2 – catalog: DONE
tools/models3d/catalog.py -> data/game/models/catalog.json: 111 brawlers, 1283 skins (1265 with geo),
216 unlisted geo files (filename fallback), 4048 animation files referenced (all exist).
Character column in skin_confs can be 'A;B' (split). Disabled hero rows skipped.
--convert implemented (geo + idle/walk/attack + decoded diffuse PNG per skin); code path tested on one skin in
scratch only (not run in bulk by the agent, see scope note).

## Phase 3 – renderer: DONE (stand-in figures)
- gamecam.py: pinhole fit to camera.json H: exact (0.00 px in-frame); pitch 54.6°, f 2893 px, dist 62.4 tiles,
  yaw 8.2°, roll 6.9°, principal point (969,379); 1 tile up ≈ 27.5 px at centre. Cached in gamecam_fit.json.
- gltf_model.py (generic glTF loader, CPU skinning, animation sampling), glrender.py (moderngl CGL headless,
  toon lighting, 2x SSAA), standin.py (original procedural figures), props.py (ball, arcs, turret, bushes,
  projectiles, outline, motion blur), hud.py (rings, bars, names, me block, static HUD).
- UI geometry measured from 11.7k trainset labels: others' bar centre 2.62 tiles above feet (69..81 px),
  ring r 0.735 tiles (rx 33-37 px, ry 22-25); me name centre 3.95 tiles (105-111 px), ring 0.87 tiles.
- tools/render_synth.py: backgrounds = trainset frames, labelled figures removed by colour-matched patch fill,
  verified with src/tracker.detect (must find nothing left), menus skipped via src/scene.menu_screen.
  YOLO labels exactly as make_yolo.fig_box/ball_box (constants parsed from make_yolo.py).
- Self-check: src/tracker.detect on 40 synth frames finds me 37/38, mates 39/55, enemies 57/67, 10 false,
  mean position error 7.4 px (s3d/check_tracker.py).

## Phase 4 – SimRenderer (sim/render3d.py): DONE (procedural map art + stand-in figures)
- Camera = observe.View/cam_centre through the fitted pinhole (same pixels as observe.project); team 1 rotated 180°.
- Map from the grid: striped pitch + lines + stands texture, boxes per wall tile (crate purple / wall orange / themed /
  barrel / fence / water), bush blocks (semi-transparent around own-team figures inside), goal frames + nets.
- Figures: stand-ins via FigureBank, anim from sim state (super event 0.7 s, shot/kick 0.4 s, walk if moving, idle),
  facing, scale from collision radius; summons (turret stand-ins), projectiles (lobs on an arc), areas, ball (arcs when
  free, at carrier's feet), spawn bubble, shadows, rings, bars/names/HP, ammo, score boxes, timer, joystick, buttons,
  respawn countdown, GOAL banner. ~60 ms/frame at ssaa=1.
- Bush colours kept below g=190: brighter greens made src/tracker think it's a green reward screen (GREEN_MAX).
- Side-by-side real/sim: datasets/synth/sim_visual/compare/compare_*.jpg (tools/sim_visual.py --compare N).

## Phase 5 – closed loop: DONE
- sim/visual_loop.py: VisionObs replaces Controller.obs for player 0: each rendered tick -> perception.Perception
  (+ optional detector.Detector; pyobjc CoreML installed in venv3d, 9 ms) -> planner via Controller; others perfect obs.
  compare(): me/mates/enemies found (feet within 40 px), fake players, wrong team, ball right/wrong/missed/fake.
- tools/sim_visual.py: MP4 + report.json + frames.jsonl + images/labels (YOLO) every n frames.
  Outputs go to datasets/synth/sim_visual/<run>/ (runs/ is outside the allowed write set).
- First 20 s test (classic): me 0.96, mates 0.86, enemies 0.61, fake 0.20/frame, ball right 0.68 / missed 0.29.
- 90 s benchmark, seed 1, Volltrefferpark, colt/bull/poco vs shelly/piper/trunk, 1801 frames at 20 Hz
  (datasets/synth/sim_visual/{classic,detector}/report.json, match.mp4, 181 images+labels each):
    classic : me 0.945, mates 0.688, enemies 0.368, fake 0.16/frame, wrong team 35, ball right 0.49 / wrong 0.06 /
              missed 0.45, 83 fake-ball frames, pos err 12 px; render 77 ms + perception 36 ms per frame
    detector: me 0.974, mates 0.575, enemies 0.541, fake 0.17/frame, wrong team 27, ball right 0.41 / wrong 0.04 /
              missed 0.55, 4 fake-ball frames, pos err 14 px
  Single-frame tracker breakdown (15 s): figures below 35 % HP almost never found (enemies 8/34, mates 0/19):
  short bar fill fails the aspect >= 3 component filter in tracker._bars (check on real frames). Enemies in
  bushes 8/22. maploc identifies the procedural map as BrawlBallV2_M8 (wall look differs from the real theme).

## Final dataset (stand-ins): datasets/synth  (1000 frames: 900 train / 100 val, data.yaml, manifest.jsonl,
examples/grid.jpg + 12 *_boxes.jpg). Objects: me 955, mate 1153, enemy 1681, ball 651, mate_spawn 80,
enemy_spawn 59. 0.14 s/frame. src/tracker agreement: me 906/955, mates 945/1153, enemies 1469/1681,
236 false, 7.5 px.

## Remaining / ideas
- Real models: user can run catalog.py --convert and render_synth.py / sim --models DIR (FigureBank loads
  <brawler>/<skin>/{idle,walk,attack}.glb; scale normalised to 1.7 tiles; root motion stripped).
  Lighting for game textures (uber shader: diffuse + lightmap/specular sctx) is approximated by toon lighting.
- Map art: theme models/tiles not used (procedural boxes); stands are plain. Ring occlusion by walls not modelled.
- Effects are generic (no per-brawler projectile sprites). Hypercharge button never shown in sim (not simulated).
- inversePretransform orientation (row vs column) unverified (only unskinned props use non-identity values).
