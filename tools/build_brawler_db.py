"""Normalisiert src/brawlers.json (Reichweiten dort pflegen) und setzt die Schätzung `over_walls` aus THROWN unten, solange sie nicht im Spiel geprüft ist.
Vorhandene Messwerte aus dem Spiel (hp, damage, class, rarity, super, power – von tools/harvest_brawlers.py) bleiben erhalten.

  .venv/bin/python tools/build_brawler_db.py

Felder je Brawler:
  range        Reichweite des Hauptangriffs in Kacheln (Liste vom 15.11.2026)
  over_walls   True = geworfener Angriff, fliegt über Mauern; False = Geschoss wird von Mauern gestoppt  (NICHT geprüft, siehe sources)
  hp, damage, power, class, rarity, super   aus der Detailseite im Spiel gelesen (Leistungsstufe `power`)
  speed        Bewegungstempo (noch nicht erfasst)
  sources      woher jedes Feld stammt: 'list' | 'game' (vom iPhone gelesen) | 'guess' (Schätzung, bitte prüfen)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
OUT = ROOT / 'src' / 'brawlers.json'

# Geworfene Angriffe (Bogenflug über Mauern) – aus dem Gedächtnis, NICHT im Spiel geprüft. Bitte korrigieren und `sources.over_walls`
# auf 'game' setzen, sobald es getestet ist.
THROWN = {'barley', 'dynamike', 'tick', 'grom', 'sprout', 'squeak', 'larry & lawrie', 'willow', 'penny'}

def load_ranges():
    """Reichweiten: aus der vorhandenen JSON-Datei (Quelle der Wahrheit); beim allerersten Erzeugen aus der alten ranges.py."""
    if OUT.exists():
        return {k: v['range'] for k, v in json.loads(OUT.read_text())['brawlers'].items()}
    raise SystemExit('src/brawlers.json fehlt – Reichweiten bitte dort pflegen')


def main():
    old = json.loads(OUT.read_text())['brawlers'] if OUT.exists() else {}
    rng = load_ranges()
    out = {}
    for key in sorted(rng):
        prev = old.get(key, {})
        e = dict(name=key.title(), range=rng[key], over_walls=key in THROWN, speed=None)
        for f in ('hp', 'damage', 'power', 'class', 'rarity', 'super', 'speed'):
            if prev.get(f) is not None:
                e[f] = prev[f]
        src = dict(range='list', over_walls='guess')
        src.update({k: v for k, v in (prev.get('sources') or {}).items() if k not in ('range',) and (k != 'over_walls' or v != 'guess' or prev.get('over_walls') == e['over_walls'])})
        e['sources'] = src
        out[key] = e
    OUT.write_text(json.dumps(dict(version=1, updated='2026-11-16', brawlers=out), ensure_ascii=False, indent=1) + '\n')
    print(len(out), 'Brawler ->', OUT)


if __name__ == '__main__':
    main()
