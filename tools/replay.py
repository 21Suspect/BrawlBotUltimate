"""Taktik auf einer Aufzeichnung (logs/replays/*.jsonl[.gz]) neu laufen lassen und mit den damaligen Entscheidungen vergleichen.

  .venv/bin/python tools/replay.py logs/replays/20261116-130000.jsonl.gz [--brawler Bull] [--attack 0,-1] [--rows]

Ausgabe: Häufigkeit der Aktionen (neu vs. aufgezeichnet), Anteil gleicher Aktion, wie oft die Laufrichtung um > 45° abweicht,
Richtungswechsel pro Minute (Zittern) und Anteil der Zeit mit Bewegung Richtung gegnerisches Tor."""
import argparse
import collections
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import recorder                                                    # noqa: E402
import strategy                                                    # noqa: E402


def run(rows, cfg):
    """Strategy über alle Zeilen laufen lassen -> Liste der neuen Entscheidungen (None, wenn der Spieler fehlt)."""
    st = strategy.Strategy()
    out = []
    for row in rows:
        tr = row['tr']
        if not tr.get('me'):
            out.append(None)
            continue
        sc = row.get('score') or [None, None]
        lead = None if sc[0] is None or sc[1] is None else sc[0] - sc[1]
        out.append(st.decide(tr, row.get('terrain'), cfg, row['t'], row.get('safety'), dict(lead=lead)))
    return out


def _ang(v):
    return math.atan2(v[1], v[0])


def summarize(rows, new):
    n = len(rows)
    why_new = collections.Counter(d['why'].split(' ')[0] for d in new if d)
    why_old = collections.Counter((r.get('d') or {}).get('why', '').split(' ')[0] for r in rows if r.get('d'))
    same = diff_dir = both = 0
    flips = 0
    last = None
    up = moving = 0
    for r, d in zip(rows, new):
        if not d:
            continue
        old = r.get('d')
        if old:
            both += 1
            same += old['why'].split(' ')[0] == d['why'].split(' ')[0]
            if old['move'] and d['move']:
                dd = abs(math.remainder(_ang(old['move']) - _ang(d['move']), math.tau))
                diff_dir += dd > math.radians(45)
        if d['move']:
            moving += 1
            up += d['move'][1] < -.3
            if last is not None and abs(math.remainder(_ang(d['move']) - last, math.tau)) > math.radians(90):
                flips += 1
            last = _ang(d['move'])
    dur = max(1e-6, rows[-1]['t'] - rows[0]['t']) if n > 1 else 1e-6
    return dict(rows=n, seconds=round(dur, 1), why_new=why_new, why_old=why_old, same_action=same / both if both else None,
                dir_changed=diff_dir / both if both else None, flips_per_min=flips / dur * 60, toward_goal=up / moving if moving else None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file')
    ap.add_argument('--brawler')
    ap.add_argument('--attack', help='ax,ay (Standard 0,-1)')
    ap.add_argument('--rows', action='store_true', help='jede Zeile ausgeben')
    a = ap.parse_args(argv)
    meta, rows = recorder.load(a.file)
    cfg = dict(brawler=a.brawler or meta.get('brawler'), autoaim=meta.get('autoaim', True))
    if a.attack:
        cfg['attack'] = [float(v) for v in a.attack.split(',')]
    elif meta.get('attack'):
        cfg['attack'] = meta['attack']
    new = run(rows, cfg)
    if a.rows:
        for r, d in zip(rows, new):
            print(f"{r['t']:7.2f}  alt={((r.get('d') or {}).get('why') or '-'):<16} neu={(d['why'] if d else '-'):<16}")
    s = summarize(rows, new)
    pct = lambda v: '-' if v is None else f'{100 * v:.0f}%'
    print(f"{a.file}: {s['rows']} Takte, {s['seconds']} s, Brawler {cfg['brawler']}")
    print('  neu     :', dict(s['why_new'].most_common()))
    print('  damals  :', dict(s['why_old'].most_common()))
    print(f"  gleiche Aktion {pct(s['same_action'])}, Richtung > 45° anders {pct(s['dir_changed'])}, "
          f"Richtungswechsel/min {s['flips_per_min']:.0f}, Bewegung Richtung Gegnertor {pct(s['toward_goal'])}")
    return s


if __name__ == '__main__':
    main()
