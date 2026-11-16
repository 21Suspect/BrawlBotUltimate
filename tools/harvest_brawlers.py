"""Liest Leben, Schaden, Klasse, Seltenheit und Super aller Brawler von den Detailseiten im Spiel (laufende App, iPhone im Hauptmenü)
und schreibt sie in src/brawlers.json (Herkunft 'game'). Es wird nichts gewählt und kein Kampf gestartet; dauert ~2-3 Minuten.

  .venv/bin/python tools/harvest_brawlers.py            # lesen und eintragen
  .venv/bin/python tools/harvest_brawlers.py --dry-run  # nur anzeigen

Die Zahlen gelten für die Leistungsstufe `power` des jeweiligen Brawlers in deinem Konto (meist 11); gesperrte Brawler zeigt das Spiel
auf Stufe 1."""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import brawlers                                                    # noqa: E402
import control                                                     # noqa: E402

FIELDS = ('hp', 'damage', 'attack_text', 'super', 'class', 'rarity', 'power')


def plausible(rec):
    return 1000 <= (rec.get('hp') or 0) <= 30000 and (rec.get('damage') is None or 50 <= rec['damage'] <= 15000)


def merge(records, db):
    """records -> db['brawlers'] einarbeiten. Rückgabe (aktualisiert, neu, unlesbar)."""
    upd, new, bad = [], [], []
    for r in records:
        if r.get('error') or not plausible(r):
            bad.append(r)
            continue
        key = brawlers.find(r['name'], .75) or brawlers.find(r.get('title'), .85)
        if key is None:
            key = re.sub(r'\s+', ' ', r['name'].strip().lower())
            db[key] = dict(name=r['name'].title(), range=brawlers.DEFAULT_RANGE, over_walls=False, speed=None,
                           sources=dict(range='guess', over_walls='guess'))
            new.append(key)
        e = db[key]
        locked = bool(r.get('locked')) or r.get('power') is None and (r.get('hp') or 0) < 4000
        for f in FIELDS:
            v = r.get(f)
            if f == 'class':
                v = brawlers.clean_class(v)
            elif f == 'rarity':
                v = brawlers.clean_rarity(v)
            elif f == 'power' and v is not None and not (1 <= v <= 11):
                v = None
            if locked and f in ('hp', 'damage', 'attack_text', 'power'):      # gesperrte Brawler zeigt das Spiel auf Stufe 1: nicht mit Stufe-11-Werten mischen
                v = None
            if v is not None:
                e[f if f != 'attack_text' else 'attack'] = v
                e.setdefault('sources', {})[f if f != 'attack_text' else 'attack'] = 'game'
        if 'super' in e:
            e['super'] = str(e['super']).title()
        upd.append(key)
    return upd, new, bad


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only-fill', action='store_true', help='Kartenliste überspringen, nur fehlende Brawler einzeln nachholen')
    ap.add_argument('--no-fill', action='store_true', help='fehlende Brawler nicht einzeln per Suche nachholen')
    ap.add_argument('--restore', default='Sirius', help='Brawler, der am Ende (nach dem Nachholen) wieder gewählt wird')
    a = ap.parse_args(argv)
    t = time.monotonic()
    if a.only_fill:
        r, recs = dict(ok=True), []
    else:
        try:
            r = control.send({'cmd': 'harvest'}, timeout=900)
        except OSError as exc:
            sys.exit(f'App nicht erreichbar: {exc}')
        recs = r.get('brawlers') or []
        print(f"{'ok' if r.get('ok') else 'FEHLER'}: {len(recs)} Karten in {time.monotonic() - t:.0f} s" + ('' if r.get('ok') else f" – {r.get('error')}"))
    path = brawlers.PATH
    data = json.loads(path.read_text())
    if recs:
        (ROOT / 'logs').mkdir(exist_ok=True)
        (ROOT / 'logs' / 'harvest_raw.json').write_text(json.dumps(recs, ensure_ascii=False, indent=1))
    upd, new, bad = merge(recs, data['brawlers'])
    upd = list(dict.fromkeys(upd))
    print(f'{len(upd)} aktualisiert, {len(new)} neu {new}, {len(bad)} unlesbar {[b["name"] for b in bad]}')
    for k in upd[:200]:
        e = data['brawlers'][k]
        print(f"  {e['name']:<16} hp {e.get('hp')!s:>6}  dmg {e.get('damage')!s:>5}  {e.get('class', '?'):<14} {e.get('rarity', '?'):<12} {e.get('super', '')}")
    if not a.no_fill:                                              # Namen, die die Kartenliste nicht geliefert hat: einzeln über die Suche (Detailseite)
        db = data['brawlers']
        locked_known = {k for k, e in db.items() if e.get('locked_in_game') or (e.get('hp') is None and e.get('class'))}
        missing = [k for k, e in db.items() if e.get('in_game') is not False and k not in locked_known
                   and (e.get('hp') is None or not e.get('class') or not e.get('rarity'))]
        for k in missing:
            name = data['brawlers'][k]['name']
            try:
                one = control.send({'cmd': 'brawler', 'name': name}, timeout=170)
            except OSError as exc:
                print('App nicht erreichbar:', exc)
                break
            if one.get('ok') and one.get('stats', {}).get('hp'):
                rec = dict(name=name.upper(), title=None, locked=False, **one['stats'])
                u2, _, b2 = merge([rec], data['brawlers'])
                print(f"  nachgeholt: {name} {'ok' if u2 else 'unplausibel'}")
            elif 'nicht freigeschaltet' in str(one.get('error')):
                data['brawlers'][k]['locked_in_game'] = True
                print(f'  {name}: nicht freigeschaltet')
            else:
                data['brawlers'][k]['in_game'] = False
                print(f"  {name}: im Spiel nicht gefunden ({one.get('error')})")
        if a.restore and missing:
            control.send({'cmd': 'brawler', 'name': a.restore}, timeout=170)
    if not a.dry_run and (upd or a.only_fill):
        data['updated'] = time.strftime('%Y-%m-%d')
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
        print('->', path)
    return 0 if r.get('ok') and not bad else 1


if __name__ == '__main__':
    sys.exit(main())
