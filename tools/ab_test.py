"""Vergleich der Taktik im Testspiel: abwechselnd neue Taktik und 'classic' (Taktik wie vor den Änderungen) je ein Spiel, Ergebnis aus logs/replays/<id>.json.

  .venv/bin/python tools/ab_test.py --rounds 3 --brawler Charlie

Der Bot wird je Spiel gestartet und nach dem Ergebnis gestoppt; es wird kein normales Spiel gespielt (Testspiel)."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import control                                                     # noqa: E402

REPLAYS = ROOT / 'logs' / 'replays'


def sidecars():
    return {p.name: p for p in REPLAYS.glob('2*.json')}


def play_one(cfg, timeout=420):
    before = set(sidecars())
    control.send({'cmd': 'bot', 'on': True, 'cfg': cfg})
    end = time.monotonic() + timeout
    result = None
    while time.monotonic() < end:
        time.sleep(3)
        new = set(sidecars()) - before
        if new:
            result = json.loads(sidecars()[sorted(new)[-1]].read_text())
            break
    control.send({'cmd': 'bot', 'on': False})
    time.sleep(1)
    for _ in range(3):                                             # evtl. schon laufendes nächstes Spiel verlassen
        try:
            control.send({'cmd': 'quit'}, timeout=120)
            break
        except Exception:
            time.sleep(2)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--brawler', default='Charlie')
    a = ap.parse_args(argv)
    base = dict(test=True, mode='Brawlball', brawler=a.brawler, lowest=False, trophies='', autoaim=True)
    rows = []
    for rnd in range(a.rounds):
        for name, extra in (('neu', {}), ('classic', dict(classic=True))):
            r = play_one(dict(base, **extra))
            res = (r or {}).get('result')
            rows.append((name, res, (r or {}).get('score'), (r or {}).get('deaths')))
            print(f'Runde {rnd + 1} {name:<8} {res}  Stand {(r or {}).get("score")}  Tode {(r or {}).get("deaths")}', flush=True)
    for name in ('neu', 'classic'):
        mine = [x for x in rows if x[0] == name]
        wins = sum(1 for x in mine if x[1] and 'SIEG' in str(x[1]).upper())
        print(f'{name}: {wins}/{len(mine)} Siege')
    return 0


if __name__ == '__main__':
    sys.exit(main())
