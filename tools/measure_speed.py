"""Bewegungstempo der Brawler im Testspiel messen (Kacheln/s) und in src/brawlers.json eintragen (`speed`, Herkunft 'game').

Je Brawler: Brawler wählen, Testspiel starten, ~1 s nach vorn laufen, Weltbewegung messen (Hintergrundverschiebung + Figur auf dem Bild, siehe
motion.py), Kampf verlassen. ~45 s je Brawler.

  .venv/bin/python tools/measure_speed.py Kaze Bolt          # bestimmte Brawler
  .venv/bin/python tools/measure_speed.py --current          # nur der gerade laufende Kampf / Brawler
  .venv/bin/python tools/measure_speed.py --all --restore Sirius   # alle (> 1 Stunde)

Vorsicht: ändert den gewählten Brawler; es wird kein normales Spiel gestartet (nur Testspiel)."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import brawlers                                                    # noqa: E402
import control                                                     # noqa: E402
import motion                                                      # noqa: E402

W, H = 1448.0, 664.0
MAX_PLAUSIBLE = 8.0                                                # Kacheln/s: schneller läuft kein Brawler, darüber ist es ein Messfehler
DIRS = ((0.0, -1.0), (1.0, -1.0), (-1.0, -1.0))                     # nach oben, schräg rechts/links (Spawn liegt unten)


def speed_from_samples(a, b):
    """a, b: Antworten des Steuerbefehls 'world' (total, me, t). -> Kacheln/s oder None (Figur fehlt / zu kurz)."""
    if not a.get('me') or not b.get('me'):
        return None
    dt = b['t'] - a['t']
    if dt < .5:
        return None
    dx = (b['me'][0] - a['me'][0]) * W - (b['total'][0] - a['total'][0])
    dy = (b['me'][1] - a['me'][1]) * H - (b['total'][1] - a['total'][1])
    tx, ty = motion.to_tiles(dx, dy, W)
    return math.hypot(tx, ty) / dt


def speed_from_series(samples, lo=.5, hi=1.2):
    """Zeitreihe von 'world'-Antworten -> Kacheln/s. Robuste Steigung der Weltposition (Theil-Sen): Median der Geschwindigkeiten über alle Paare von
    Messungen im Abstand lo..hi Sekunden, getrennt für x und y (Kacheln). Einzelne Messfehler und kurze Wandstopps verschieben den Median kaum.
    None, wenn zu wenig Messungen mit Figur."""
    pts = [x for x in samples if x.get('me')]
    sx, sy = [], []
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            dt = b['t'] - a['t']
            if dt < lo:
                continue
            if dt > hi:
                break
            dx = (b['me'][0] - a['me'][0]) * W - (b['total'][0] - a['total'][0])
            dy = (b['me'][1] - a['me'][1]) * H - (b['total'][1] - a['total'][1])
            tx, ty = motion.to_tiles(dx, dy, W)
            sx.append(tx / dt)
            sy.append(ty / dt)
    if len(sx) < 6:
        return None
    sx.sort()
    sy.sort()
    v = math.hypot(sx[len(sx) // 2], sy[len(sy) // 2])
    return v if v <= MAX_PLAUSIBLE else None


def measure_current(dirs=DIRS, run=2.0, settle=.4, hz=8):
    """Läuft im aktuellen Kampf: pro Richtung `run` s lang die Weltposition abtasten, das beste Ergebnis nehmen."""
    best = None
    for d in dirs:
        control.send({'cmd': 'move', 'dx': d[0], 'dy': d[1]})
        time.sleep(settle)                                         # Anlaufen
        series = []
        end = time.monotonic() + run
        while time.monotonic() < end:
            series.append(control.send({'cmd': 'world'}))
            time.sleep(1.0 / hz)
        control.send({'cmd': 'stop'})
        v = speed_from_series(series)
        if v is not None and (best is None or v > best):
            best = v
        time.sleep(.3)
    return best


def wait_for_fight(timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        w = control.send({'cmd': 'world'})
        if w.get('battle') and w.get('me'):
            return True
        time.sleep(.4)
    return False


def measure_brawler(name):
    r = control.send({'cmd': 'brawler', 'name': name}, timeout=170)
    if not r.get('ok'):
        return None, f"Brawler: {r.get('error')}"
    r = control.send({'cmd': 'testmatch'}, timeout=170)
    if not r.get('ok'):
        return None, f"Testspiel: {r.get('error')}"
    try:
        if not wait_for_fight():
            return None, 'Kampf/Figur nicht erkannt'
        time.sleep(3.0)                                            # Countdown/Start abwarten
        v = measure_current()
        return v, None if v else 'keine Messung'
    finally:
        control.send({'cmd': 'release'})
        control.send({'cmd': 'quit'}, timeout=170)


def store(results):
    path = brawlers.PATH
    data = json.loads(path.read_text())
    for name, v in results.items():
        key = brawlers.find(name, .9) or name.lower()
        e = data['brawlers'].get(key)
        if e is None or v is None:
            continue
        e['speed'] = round(v, 2)
        e.setdefault('sources', {})['speed'] = 'game'
    data['updated'] = time.strftime('%Y-%m-%d')
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('names', nargs='*')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--current', action='store_true')
    ap.add_argument('--restore')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args(argv)
    results = {}
    if a.current:
        v = measure_current()
        print(f'aktuell: {v:.2f} Kacheln/s' if v else 'keine Messung')
        return 0
    names = [n for n in brawlers.names() if brawlers.get(n).get('hp')] if a.all else a.names
    if not names:
        ap.error('Namen angeben, --current oder --all')
    for n in names:
        v, err = measure_brawler(n)
        results[n] = v
        print(f"{n:<16} {('%.2f Kacheln/s' % v) if v else 'FEHLER: ' + str(err)}", flush=True)
        if not a.dry_run:
            store({n: v})
    if a.restore:
        control.send({'cmd': 'brawler', 'name': a.restore}, timeout=170)
    return 0


if __name__ == '__main__':
    sys.exit(main())
