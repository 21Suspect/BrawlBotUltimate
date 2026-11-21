"""Visual closed-loop sim match: rendered frames -> the bot's real perception -> planner -> sim (player 0); others on perfect
observations. Writes match.mp4, report.json (perception vs ground truth), frames.jsonl, and optionally images/ + labels/ (YOLO).

  venv/bin/python -I tools/sim_visual.py --seconds 30 --out datasets/synth/sim_visual/demo
  venv/bin/python -I tools/sim_visual.py --seconds 150 --render-every 2 --save-every 5 --detector --out datasets/synth/sim_visual/full
  venv/bin/python -I tools/sim_visual.py --compare 6 --out datasets/synth/sim_visual/compare     # real frame above sim frame, 6 pairs
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--map', default='Volltrefferpark')
    ap.add_argument('--blue', default='colt,bull,poco', help='team of player 0 (comma separated brawler keys)')
    ap.add_argument('--red', default='shelly,piper,trunk')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--seconds', type=float, default=30.0)
    ap.add_argument('--layer', default='v2')
    ap.add_argument('--render-every', type=int, default=1, help='render + perceive every n ticks (20 ticks/s)')
    ap.add_argument('--save-every', type=int, default=0, help='save every n-th rendered frame as image + YOLO label')
    ap.add_argument('--detector', action='store_true', help='also run src/detector.Detector (YOLO) inside the perception')
    ap.add_argument('--models', help='glTF model directory for the figures (default: procedural stand-ins)')
    ap.add_argument('--ssaa', type=int, default=1)
    ap.add_argument('--no-video', action='store_true')
    ap.add_argument('--out', default=str(ROOT / 'datasets' / 'synth' / 'sim_visual' / 'demo'))
    ap.add_argument('--compare', type=int, default=0, help='only write N side-by-side images (real trainset frame / sim frame)')
    a = ap.parse_args()
    if a.compare:
        return compare_frames(a)
    from sim.visual_loop import run_visual_match
    rep = run_visual_match(a.map, (a.blue.split(','), a.red.split(',')), a.seed, a.seconds, a.layer, 'v2', a.out,
                           a.render_every, a.detector, not a.no_video, a.save_every, a.models, a.ssaa)
    print('report:', Path(a.out) / 'report.json')
    return rep


def compare_frames(a):
    import random
    import cv2
    import numpy as np
    from sim.observe import Controller, TerrainCache
    from sim.render3d import SimRenderer
    from sim.world import World
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    w = World(a.map, (a.blue.split(','), a.red.split(',')), seed=a.seed)
    cache = TerrainCache(w, 'all', False)
    ctls = [Controller(w, p.pid, 'v2', terrain_cache=cache, bush_mask=False) for p in w.players]
    sr = SimRenderer(w, seed=a.seed, ssaa=max(1, a.ssaa), models_dir=a.models)
    reals = sorted((ROOT / 'logs' / 'trainset').glob('*/*.jpg'))
    rng = np.random.default_rng(a.seed)
    k, step = 0, int(20 * 4)
    while k < a.compare and not w.done:
        w.step({c.pid: c.act() for c in ctls})
        sr.observe_events()
        if w.tick % step == 0 and w.players[0].alive:
            img, gt = sr.frame(0)
            real = cv2.imread(str(reals[int(rng.integers(len(reals)))]))
            real = cv2.resize(real, (1448, 664)) if real is not None else np.zeros((664, 1448, 3), np.uint8)
            pair = np.vstack([real, img[..., ::-1]])
            cv2.putText(pair, 'real', (12, 650), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.putText(pair, 'sim', (12, 1314), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            cv2.imwrite(str(out / f'compare_{k:02d}.jpg'), pair, [cv2.IMWRITE_JPEG_QUALITY, 88])
            k += 1
    print(k, 'pairs ->', out)


if __name__ == '__main__':
    main()
