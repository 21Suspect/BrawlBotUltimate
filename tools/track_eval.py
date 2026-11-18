"""Tracking offline prüfen: Bilderfolge (logs/burst/<ordner>, mit `control burst` aufgenommen) durch den Tracker schicken und Auffälligkeiten melden.

  .venv/bin/python tools/track_eval.py logs/burst/b1 [--save-dir ordner]      # Zusammenfassung + Bilder der auffälligen Stellen

Kennzahlen je Bilderfolge:
  me_jumps      Sprünge der eigenen Figur zwischen zwei Bildern (die Kamera folgt dem Spieler: sie bleibt fast an derselben Stelle)
  me_flicker    Figur kurz weg und wieder da (<= 3 Bilder)
  count_flicker Anzahl Gegner/Mitspieler springt für 1-2 Bilder (+1/-1 und zurück)
  fig_jumps     Gegner/Mitspieler, die zwischen zwei Bildern > 0,12 Bildbreiten springen, obwohl in beiden Bildern dieselbe Anzahl da ist (falsche Zuordnung)
  static_fp     Figuren, die > 40 Bilder an derselben Stelle ohne Bewegung stehen (Verdacht: Kulisse wie Anzeigetafel)"""
import argparse
import math
import re
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import tracker                                                     # noqa: E402


def load_frames(folder):
    out = []
    for f in sorted(Path(folder).glob('*.jpg')):
        m = re.match(r'(\d+)_(\d+)\.jpg', f.name)
        out.append((int(m.group(2)) / 1000.0 if m else len(out) * .1, f))
    return out


def run(folder, make_tracker=tracker.Tracker, limit=None):
    """-> Liste (t, Dateiname, Ergebnis) mit dem Tracker wie in der App (ein Tracker über die ganze Folge)."""
    tk = make_tracker()
    res = []
    for i, (t, f) in enumerate(load_frames(folder)):
        if limit and i >= limit:
            break
        img = cv2.imread(str(f))
        res.append((t, f, tk.update(img, t)))
    return res


def analyse(res, jump_me=.06, jump_fig=.12):
    ev = dict(me_jumps=[], me_flicker=[], count_flicker=[], fig_jumps=[], static_fp=[])
    prev_me = None
    present = [r[2]['me'] is not None for r in res]
    for i, (t, f, r) in enumerate(res):
        me = r['me']
        if me and prev_me and math.hypot(me['x'] - prev_me['x'], (me['y'] - prev_me['y']) * .46) > jump_me:
            ev['me_jumps'].append((i, f.name))
        if me:
            prev_me = me
    for i in range(1, len(res) - 3):
        if present[i - 1] and not present[i] and any(present[i + 1:i + 4]) and res[i - 1][2]['battle']:
            ev['me_flicker'].append((i, res[i][1].name))
    for kind in ('enemies', 'mates'):
        counts = [len(r[2][kind]) for r in res]
        for i in range(1, len(res) - 2):
            if counts[i] != counts[i - 1] and (counts[i + 1] == counts[i - 1] or counts[i + 2] == counts[i - 1]):
                ev['count_flicker'].append((i, res[i][1].name, kind, counts[i - 1], counts[i]))
        for i in range(1, len(res)):
            a, b = res[i - 1][2][kind], res[i][2][kind]
            if a and len(a) == len(b):
                for x in b:
                    d = min(math.hypot(x['x'] - y['x'], (x['y'] - y['y']) * .46) for y in a)
                    if d > jump_fig:
                        ev['fig_jumps'].append((i, res[i][1].name, kind, round(d, 2)))
        still = {}
        for i, (_t, f, r) in enumerate(res):
            for x in r[kind]:
                key = (round(x['x'] * 40), round(x['y'] * 40))
                still.setdefault(key, []).append(i)
        for key, idx in still.items():
            if len(idx) > 40:
                ev['static_fp'].append((kind, key[0] / 40, key[1] / 40, len(idx)))
    return ev


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder')
    ap.add_argument('--save-dir')
    a = ap.parse_args(argv)
    res = run(a.folder)
    ev = analyse(res)
    print(f'{a.folder}: {len(res)} Bilder; ' + ', '.join(f'{k} {len(v)}' for k, v in ev.items()))
    for k, v in ev.items():
        if v:
            print(' ', k, v[:6])
    if a.save_dir:
        Path(a.save_dir).mkdir(parents=True, exist_ok=True)
        import render_screenshots as rs
        names = {x[1] for k in ('me_jumps', 'me_flicker', 'count_flicker', 'fig_jumps') for x in ev[k]}
        for t, f, r in res:
            if f.name in names:
                img = cv2.imread(str(f))
                cv2.imwrite(str(Path(a.save_dir) / f.name), rs.draw(img, dict(r, terrain=dict(walls=[], drums=[]), dist=dict(mates=[], enemies=[]), paths=None, hp=None, safety=None, brawler='Charlie', ball=None)))
    return ev


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'tools'))
    main()
