"""A/B comparison of bot versions from real games: groups recordings (logs/replays/*.jsonl.gz, meta 'planner'/'vision') and game logs
(logs/games/*.json, bot settings) by version and compares results and behaviour flags.

  .venv/bin/python tools/ab_report.py --since 20261119-1145
  .venv/bin/python tools/ab_report.py --since 20261119-1145 --key vision

Play metrics (per minute of tracked play, from tools/judge.py): deaths, low-HP pushes, flip-flops, stuck, damage taken while passive,
carrying into enemies, estimated hit rate, wasted shots. Results (per game, from the result screen): win rate. With few games the
differences are noisy: the report prints the number of games and a rough 95 % interval for the win rate."""
import argparse
import collections
import glob
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))
import judge            # noqa: E402
import replay_metrics   # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--since', default='')
    ap.add_argument('--key', default='planner', choices=('planner', 'vision', 'brawler'))
    a = ap.parse_args(argv)
    groups = collections.defaultdict(lambda: collections.Counter())
    games = collections.defaultdict(lambda: collections.Counter())
    for f in sorted(glob.glob(str(ROOT / 'logs' / 'replays' / '*.jsonl*'))):
        if replay_metrics._stamp(Path(f).name) < a.since:
            continue
        meta, rows = replay_metrics.load_rows(f)
        if len(rows) < 20:
            continue
        k = (meta or {}).get(a.key) or ('v1' if a.key == 'planner' else '?')       # untagged = before planner v2 existed
        rep, flags = judge.judge(f)
        g = groups[k]
        g['seconds'] += rep.get('seconds') or 0
        g['files'] += 1
        g['hits'] += rep.get('hits') or 0
        g['misses'] += rep.get('misses') or 0
        g['shots'] += sum((rep.get('shots') or {}).values())
        g['wasted'] += rep.get('wasted_shots') or 0
        for fl, n in (rep.get('flags') or {}).items():
            g['flag_' + fl] += n
        for act, pct in (rep.get('actions') or {}).items():
            g['act_' + act] += pct * (rep.get('seconds') or 0) / 100
    for f in sorted(glob.glob(str(ROOT / 'logs' / 'games' / '*.json'))):
        if replay_metrics._stamp(Path(f).name) < a.since:
            continue
        try:
            gl = json.load(open(f, encoding='utf-8'))
        except ValueError:
            continue
        b = gl.get('bot') or {}
        k = b.get(a.key) or ('v1' if a.key == 'planner' else '?')
        res = str(gl.get('ergebnis') or '').upper()
        games[k]['games'] += 1
        games[k]['wins' if 'SIEG' in res else 'losses'] += 1
    keys = sorted(set(groups) | set(games))
    print(f'A/B by {a.key} since {a.since or "start"}')
    for k in keys:
        g, r = groups[k], games[k]
        mins = max(g['seconds'] / 60, 1e-6)
        n = r['games']
        wr = r['wins'] / n if n else 0
        ci = 1.96 * math.sqrt(wr * (1 - wr) / n) if n else 0
        print(f'\n== {k}: {n} games, win rate {100 * wr:.0f} % (+-{100 * ci:.0f}), {mins:.1f} min tracked in {g["files"]} recordings')
        hr = g['hits'] / max(1, g['hits'] + g['misses'])
        print(f'   est. hit rate {100 * hr:.0f} %   wasted shots {g["wasted"]}/{g["shots"]}')
        for fl in ('death', 'low_hp_push', 'flip_flop', 'stuck', 'hit_while_passive', 'carry_into_enemy', 'idle'):
            print(f'   {fl:18s} {g["flag_" + fl] / mins:6.2f} /min')
        acts = sorted(((v, kk[4:]) for kk, v in g.items() if kk.startswith('act_')), reverse=True)[:6]
        print('   time share: ' + ', '.join(f'{name} {100 * v / max(1, g["seconds"]):.0f}%' for v, name in acts))


if __name__ == '__main__':
    main()
