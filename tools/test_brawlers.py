"""Live-Test der Brawler-Auswahl gegen die laufende App (iPhone verbunden, Hauptmenü). Wählt nacheinander Brawler und meldet je Name
ok / Fehler / Dauer. Kein Kampf wird gestartet; zum Schluss wird optional ein Brawler wieder eingestellt.

  .venv/bin/python tools/test_brawlers.py Tara Sirius "Mr. P" "R-T"
  .venv/bin/python tools/test_brawlers.py --all --restore Sirius      # alle Namen aus ranges.py (dauert ~20 s je Brawler)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import control                                                     # noqa: E402
import ranges                                                      # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('names', nargs='*')
    ap.add_argument('--all', action='store_true', help='alle Brawler aus ranges.py')
    ap.add_argument('--restore', help='diesen Brawler am Ende wieder einstellen')
    a = ap.parse_args(argv)
    names = ranges.brawler_names() if a.all else a.names
    if not names:
        ap.error('Namen angeben oder --all')
    rows = []
    for n in names:
        t = time.monotonic()
        try:
            r = control.send({'cmd': 'brawler', 'name': n}, timeout=170)
        except OSError as exc:
            sys.exit(f'App nicht erreichbar: {exc}')
        dt = time.monotonic() - t
        rows.append((n, r, dt))
        print(f"{'ok ' if r.get('ok') else 'FEHL'}  {n:<16} {dt:5.1f} s  {'' if r.get('ok') else r.get('error')}  "
              f"{'(Liste durchblättert)' if r.get('ok') and not r.get('searched') else ''}", flush=True)
    if a.restore:
        control.send({'cmd': 'brawler', 'name': a.restore}, timeout=170)
    bad = [n for n, r, _ in rows if not r.get('ok')]
    print(f'\n{len(rows) - len(bad)}/{len(rows)} ok' + (f', Fehler: {bad}' if bad else ''))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
