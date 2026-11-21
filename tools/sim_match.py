"""Headless A/B of two decision layers in the Brawl Ball simulator (sim/): N matches, win rate with a 95 % interval, goals, takedowns,
deaths, damage, time with the ball, speed (sim-seconds per wall-second).

  .venv/bin/python tools/sim_match.py --blue v2 --red v1 --map Volltrefferpark --brawlers random --n 200
  .venv/bin/python tools/sim_match.py --blue v2 --red v1 --brawlers "Trunk,Pierce,Colt" --map Flipperträume --n 100 --jobs 8
Layers: v2 (src/planner.Planner), v1 (src/strategy.Strategy), v1c (Strategy, classic mode), idle (does nothing).
Sides alternate (odd matches: blue starts at the top) so map/side bias cancels. --owner-labels planner emulates a bot whose
planner understands the ball owner labels of src/ball.py (see sim/README.md, 'owner label mismatch')."""
import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import data  # noqa: E402

# brawlers the profiles/planner know well and that cover the generic ability kinds (used by --brawlers random)
POOL = ['shelly', 'colt', 'bull', 'brock', 'el primo', 'poco', 'piper', 'jessie', 'nita', 'dynamike', 'barley', 'rico', 'darryl', 'penny',
        'frank', 'bea', 'pam', 'mortis', 'tara', 'gene', 'max', 'spike', 'crow', 'leon', 'tick', 'emz', 'stu', 'gale', 'surge', 'colette',
        'belle', 'trunk', 'pierce', 'jae-yong', 'byron', 'edgar', 'griff', 'ash', 'lola', 'fang', 'eve', 'janet', 'bonnie', 'otis', 'sam',
        'gus', 'buster', 'chester', 'gray', 'mandy', 'rosa', 'jacky', 'carl', '8-bit', 'sprout', 'bibi', 'squeak', 'amber', 'meg', 'lou']


def pick_brawlers(spec, rng):
    """'random' -> 3 random from POOL (no duplicates), 'Trunk,Pierce,Colt' -> those (data keys)."""
    if not spec or spec.lower() == 'random':
        pool = [k for k in POOL if data.find_key(k)]
        return rng.sample(pool, 3)
    out = []
    for n in spec.split(','):
        k = data.find_key(n.strip())
        if k is None:
            raise SystemExit(f'unknown brawler {n!r}')
        out.append(k)
    while len(out) < 3:
        out.append(out[-1])
    return out[:3]


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def _job(args):
    from sim.match import run_match
    i, a = args
    rng = random.Random(a['seed'] * 100003 + i)
    blue = pick_brawlers(a['brawlers'], rng)
    if a['red_brawlers']:
        red = pick_brawlers(a['red_brawlers'], rng)
    elif (a['brawlers'] or 'random').lower() == 'random':
        red = pick_brawlers('random', rng) if not a['mirror'] else list(blue)
    else:
        red = list(blue)
    r = run_match(a['map'], (a['blue'], a['red']), (blue, red), seed=a['seed'] * 100003 + i, swap=bool(i % 2),
                  decide_every=a['decide_every'], latency_ticks=a['latency'], owner_labels=a['owner_labels'], walls=a['walls'])
    return r


def summarize(results, a):
    n = len(results)
    wins = sum(1 for r in results if r['winner'] == 'blue')
    losses = sum(1 for r in results if r['winner'] == 'red')
    draws = n - wins - losses
    p, lo, hi = wilson(wins + .5 * draws, n)
    print(f"\n{a['blue']} (blue) vs {a['red']} (red) on {a['map']}, {n} matches, brawlers={a['brawlers']}"
          f"{' mirror' if a['mirror'] else ''}, owner_labels={a['owner_labels']}")
    print(f"  blue wins {wins}, red wins {losses}, draws {draws}  ->  blue score rate {p:.3f}  (95% CI {lo:.3f} .. {hi:.3f}, draws = 0.5)")
    pd, lod, hid = wilson(wins, wins + losses) if wins + losses else (0, 0, 1)
    print(f"  decided matches: blue {pd:.3f} (95% CI {lod:.3f} .. {hid:.3f})")
    keys = ('goals', 'takedowns', 'deaths', 'damage', 'damage_taken', 'ball_s', 'kicks', 'passes', 'supers', 'gadgets', 'shots', 'hits')
    print(f"  per match (mean):  {'':10s}" + ''.join(f'{k:>11s}' for k in keys))
    for side in ('blue', 'red'):
        print(f"  {'':18s}{side:10s}" + ''.join(f"{sum(r['stats'][side][k] for r in results) / max(1, n):11.1f}" for k in keys))
    dur = sum(r['t'] for r in results) / max(1, n)
    sim_s = sum(r['sim_s'] for r in results)
    wall = sum(r['wall_s'] for r in results)
    print(f"  match length {dur:.1f} s (mean), overtime/draws {sum(1 for r in results if r['t'] > 150.01)}; "
          f"speed {sim_s / max(wall, 1e-9):.1f} sim-s per wall-s per process ({sum(r['decisions'] for r in results) / max(wall, 1e-9):.0f} decisions/s)")
    return dict(n=n, blue_wins=wins, red_wins=losses, draws=draws, score_rate=p, ci=(lo, hi), mean_t=dur,
                speed=sim_s / max(wall, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blue', default='v2')
    ap.add_argument('--red', default='v1')
    ap.add_argument('--map', default='Volltrefferpark')
    ap.add_argument('--brawlers', default='random', help='random or "Trunk,Pierce,Colt" (blue; red the same unless --red-brawlers)')
    ap.add_argument('--red-brawlers', default=None)
    ap.add_argument('--mirror', action='store_true', help='random brawlers, but red gets the same three as blue')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--decide-every', type=int, default=2, help='ticks between decisions (2 = 10 Hz)')
    ap.add_argument('--latency', type=int, default=2, help='ticks from decision to effect (2 = 100 ms)')
    ap.add_argument('--owner-labels', default='perception', choices=('perception', 'planner'))
    ap.add_argument('--walls', default='all', choices=('all', 'visible'))
    ap.add_argument('--json', default=None, help='write all match results to this file')
    a = vars(ap.parse_args())
    t0 = time.perf_counter()
    jobs = [(i, a) for i in range(a['n'])]
    if a['jobs'] > 1:
        with ProcessPoolExecutor(a['jobs']) as ex:
            results = list(ex.map(_job, jobs, chunksize=2))
    else:
        results = []
        for j in jobs:
            results.append(_job(j))
            if len(results) % 10 == 0:
                print(f'  {len(results)}/{a["n"]} matches', flush=True)
    s = summarize(results, a)
    wall = time.perf_counter() - t0
    print(f"  total wall {wall:.1f} s -> {sum(r['sim_s'] for r in results) / wall:.1f} sim-s per wall-s overall ({a['jobs']} jobs)")
    if a['json']:
        Path(a['json']).write_text(json.dumps(dict(args=a, summary=s, results=results), indent=1, default=str))


if __name__ == '__main__':
    main()
