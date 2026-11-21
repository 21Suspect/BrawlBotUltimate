"""Render a simulated Brawl Ball match (or a single frame) to PNG frames / MP4 for debugging.

  .venv/bin/python tools/sim_render.py --blue v2 --red v1 --map Volltrefferpark --brawlers "Colt,Bull,Poco" --out runs/sim_render
  .venv/bin/python tools/sim_render.py --frame 300 --out /tmp/f.png        # single frame after 300 ticks
  options: --every 2 (render every n-th tick), --fps 10, --seed, --swap, --view (add the decision layer's screen view of player 0)"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import render  # noqa: E402
from sim.match import run_match  # noqa: E402
from tools.sim_match import pick_brawlers  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blue', default='v2')
    ap.add_argument('--red', default='v1')
    ap.add_argument('--map', default='Volltrefferpark')
    ap.add_argument('--brawlers', default='random')
    ap.add_argument('--red-brawlers', default=None)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--swap', action='store_true')
    ap.add_argument('--every', type=int, default=2)
    ap.add_argument('--fps', type=float, default=10.0)
    ap.add_argument('--px', type=int, default=22)
    ap.add_argument('--frame', type=int, default=None, help='only this tick -> one PNG')
    ap.add_argument('--max-s', type=float, default=None)
    ap.add_argument('--view', action='store_true', help="also draw player 0's perception (screen fractions)")
    ap.add_argument('--out', default='runs/sim_render')
    a = ap.parse_args()
    import random
    rng = random.Random(a.seed)
    blue = pick_brawlers(a.brawlers, rng)
    red = pick_brawlers(a.red_brawlers or a.brawlers, rng) if (a.red_brawlers or a.brawlers.lower() == 'random') else blue
    out = Path(a.out)
    frames = []
    names = {0: 'red' if a.swap else 'blue', 1: 'blue' if a.swap else 'red'}

    def on_tick(world, ctls):
        if a.frame is not None:
            if world.tick == a.frame:
                frames.append(_frame(world, ctls, names, a))
                world.done = True
            return
        if world.tick % a.every == 0:
            frames.append(_frame(world, ctls, names, a))

    res = run_match(a.map, (a.blue, a.red), (blue, red), seed=a.seed, swap=a.swap, on_tick=on_tick, max_s=a.max_s)
    if a.frame is not None:
        p = out if out.suffix == '.png' else out.with_suffix('.png')
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), frames[-1])
        print('frame ->', p)
        return
    if out.suffix == '.mp4':
        out.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), a.fps, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()
        print(f'{len(frames)} frames -> {out}')
    else:
        out.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(frames):
            cv2.imwrite(str(out / f'f{k:05d}.png'), f)
        print(f'{len(frames)} frames -> {out}/')
    print('result:', res['winner'], res['score'], f"t={res['t']:.1f}s", 'blue', blue, 'red', red)


def _frame(world, ctls, names, a):
    img = render.draw(world, a.px, ctls, names)
    if a.view:
        from sim.observe import Observer               # separate observer: the controller's own (stateful) observer stays untouched
        obs = Observer(world, 0, memory=False, terrain_cache=ctls[0].obs.terrain)
        v = render.draw_view(obs.perceive() if world.players[0].alive else {}, (img.shape[1] * 2, int(img.shape[1] * 2 * 664 / 1448)))
        v = cv2.resize(v, (img.shape[1], int(img.shape[1] * 664 / 1448)))
        img = np.vstack([img, v])
    return img


if __name__ == '__main__':
    main()
