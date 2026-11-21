"""Closed loop: the bot's REAL vision on rendered sim frames drives one player.

Every rendered tick: SimRenderer draws player 0's 1448x664 frame -> src/perception.Perception.process (optionally with
src/detector.Detector) -> its result feeds src/planner.Planner through the usual sim Controller logic (decision rate, latency,
shot limit, abilities, stuck) -> world action. All other players use Controller on perfect observations.
Per frame the ground truth (YOLO lines, tools/make_yolo.py convention) is kept and compared with what the perception reported.

    from sim.visual_loop import run_visual_match
    rep = run_visual_match('Volltrefferpark', brawlers=(['colt', 'bull', 'poco'], ['shelly', 'piper', 'trunk']), seconds=30,
                           out_dir='datasets/synth/sim_visual/demo')
"""
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import data
from . import rules as R
from .observe import Controller, TerrainCache, View
from .render3d import SimRenderer
from .world import World

SRC = str(data.ROOT / 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

W, H = 1448, 664
MATCH_PX = 40.0          # a detection within this many pixels (|dx| + |dy| of the feet point) counts as the same figure
BALL_PX = 30.0


class VisionObs:
    """Stands in for observe.Observer inside a Controller: perceive() returns the real perception's result for the latest
    rendered frame (the loop renders + runs the perception every rendered tick and stores it here)."""

    def __init__(self, world, pid):
        self.w, self.pid = world, pid
        self.view = View(world, world.players[pid].team)
        self.res = None

    def perceive(self):
        return self.res or dict(battle=False, me=None)

    def ground_vec_to_world(self, v):
        return self.view.vec(float(v[0]), float(v[1]))


def _figs(res):
    out = []
    if res.get('me'):
        out.append(('me', res['me']))
    for k, c in (('mates', 'mate'), ('enemies', 'enemy')):
        for f in res.get(k) or []:
            if f.get('stale'):
                continue
            out.append(('spawn' if f.get('spawn') else c, f))
    return out


def compare(gt, res):
    """Perception result vs ground truth of one frame -> counts."""
    c = dict(me_gt=0, me_ok=0, mate_gt=0, mate_ok=0, enemy_gt=0, enemy_ok=0, fake=0, wrong_team=0,
             ball_gt=0, ball_ok=0, ball_wrong=0, ball_missed=0, ball_fake=0, err_px=[])
    det = _figs(res) if res and res.get('battle') else []
    used = set()
    gts = [o for o in gt['objects'] if o.get('cls') in ('me', 'mate', 'enemy') and o.get('on_screen')
           and 0 <= o['x'] <= 1 and .02 <= o['y'] <= 1]
    for o in gts:
        k = o['cls']
        c[k + '_gt'] += 1
        best = None
        for j, (dk, d) in enumerate(det):
            if j in used:
                continue
            e = abs(d['x'] - o['x']) * W + abs(d['y'] - o['y']) * H
            if e < MATCH_PX and (best is None or e < best[0]):
                best = (e, j, dk, d)
        if best:
            used.add(best[1])
            if best[2] == k:
                c[k + '_ok'] += 1
                c['err_px'].append(best[0])
            else:
                c['wrong_team'] += 1
    spawn_gt = [o for o in gt['objects'] if o.get('cls') in ('mate_spawn', 'enemy_spawn')]
    for j, (dk, d) in enumerate(det):
        if j in used:
            continue
        if any(abs(d['x'] - o['x']) * W + abs(d['y'] - o['y']) * H < MATCH_PX for o in spawn_gt):
            continue                                   # a summon reported as a figure is not a fake player
        c['fake'] += 1
    gb = [o for o in gt['objects'] if o.get('cls') == 'ball']
    pb = (res or {}).get('ball') if res and res.get('battle') else None
    seen = pb is not None and pb.get('state') in ('seen', 'held') and pb.get('x') is not None
    if gb:
        c['ball_gt'] = 1
        if seen:
            e = math.hypot((pb['x'] - gb[0]['x']) * W, (pb['y'] - gb[0]['y']) * H)
            if e < BALL_PX or (gb[0].get('carried') and pb.get('state') == 'held' and e < 2 * BALL_PX):
                c['ball_ok'] = 1
            else:
                c['ball_wrong'] = 1
        else:
            c['ball_missed'] = 1
    elif seen:
        c['ball_fake'] = 1
    return c


def run_visual_match(map_name='Volltrefferpark', brawlers=(('colt', 'bull', 'poco'), ('shelly', 'piper', 'trunk')), seed=0,
                     seconds=30.0, layer='v2', other_layer='v2', out_dir=None, render_every=1, detector=False, video=True,
                     save_every=0, models_dir=None, ssaa=1, quiet=False):
    random.seed(seed)
    world = World(map_name, (list(brawlers[0]), list(brawlers[1])), seed=seed)
    cache = TerrainCache(world, 'all', False)
    ctls = [Controller(world, p.pid, layer if p.pid == 0 else other_layer, terrain_cache=cache, bush_mask=False)
            for p in world.players]
    vis = ctls[0]
    vobs = VisionObs(world, 0)
    vis.obs = vobs
    import perception
    import screens
    det = None
    if detector:
        try:
            import detector as det_mod
            det = det_mod.Detector()
        except Exception as e:  # pragma: no cover
            print('detector unavailable:', e)
    perc = perception.Perception(screens.ScreenClassifier(), det)
    sr = SimRenderer(world, seed=seed, ssaa=ssaa, models_dir=models_dir)
    out = Path(out_dir) if out_dir else None
    vw = None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        if save_every:
            for sub in ('images', 'labels'):
                (out / sub).mkdir(exist_ok=True)
    tot = None
    per_frame = []
    t0 = time.perf_counter()
    t_render = t_perc = 0.0
    n_frames = 0
    limit = seconds
    while not world.done and world.wall_t < limit:
        if world.tick % render_every == 0:
            a = time.perf_counter()
            img, gt = sr.frame(0)
            b = time.perf_counter()
            bgr = np.ascontiguousarray(img[..., ::-1])
            res = perc.process(bgr, world.wall_t)
            c = time.perf_counter()
            t_render += b - a
            t_perc += c - b
            vobs.res = res if res.get('battle') else None
            cmp_ = compare(gt, res)
            per_frame.append(dict(t=round(world.wall_t, 2), **{k: v for k, v in cmp_.items() if k != 'err_px'}))
            if tot is None:
                tot = {k: (0 if k != 'err_px' else []) for k in cmp_}
            for k, v in cmp_.items():
                tot[k] = tot[k] + v
            if out and video:
                if vw is None:
                    vw = cv2.VideoWriter(str(out / 'match.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 20.0 / render_every, (W, H))
                vw.write(bgr)
            if out and save_every and n_frames % save_every == 0:
                name = f'f{world.tick:06d}'
                cv2.imwrite(str(out / 'images' / f'{name}.jpg'), bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
                (out / 'labels' / f'{name}.txt').write_text('\n'.join(gt['yolo']) + ('\n' if gt['yolo'] else ''))
            n_frames += 1
        acts = {}
        for ctl in ctls:
            acts[ctl.pid] = ctl.act()
        world.step(acts)
        sr.observe_events()
    if vw is not None:
        vw.release()
    wall = time.perf_counter() - t0
    tot = tot or {}
    rate = lambda a, b: round(tot.get(a, 0) / tot[b], 3) if tot.get(b) else None
    rep = dict(map=world.map.name, brawlers=[list(b) for b in brawlers], seed=seed, sim_s=round(world.wall_t, 1),
               score=list(world.score), frames=n_frames, wall_s=round(wall, 1),
               ms_render=round(1000 * t_render / max(n_frames, 1), 1), ms_perception=round(1000 * t_perc / max(n_frames, 1), 1),
               me_found=rate('me_ok', 'me_gt'), mates_found=rate('mate_ok', 'mate_gt'), enemies_found=rate('enemy_ok', 'enemy_gt'),
               fake_players_per_frame=round(tot.get('fake', 0) / max(n_frames, 1), 3),
               wrong_team=tot.get('wrong_team', 0),
               ball_right=rate('ball_ok', 'ball_gt'), ball_wrong=rate('ball_wrong', 'ball_gt'), ball_missed=rate('ball_missed', 'ball_gt'),
               ball_fake_frames=tot.get('ball_fake', 0),
               mean_pos_err_px=round(float(np.mean(tot['err_px'])), 2) if tot.get('err_px') else None,
               counts={k: v for k, v in tot.items() if k != 'err_px'},
               player0=dict(stats=world.players[0].stats, decisions=vis.n_decide, errors=vis.errors),
               detector=bool(det))
    if out:
        (out / 'report.json').write_text(json.dumps(rep, indent=1))
        with open(out / 'frames.jsonl', 'w') as fh:
            for r in per_frame:
                fh.write(json.dumps(r) + '\n')
    if not quiet:
        print(json.dumps({k: v for k, v in rep.items() if k not in ('counts', 'player0')}))
    return rep
