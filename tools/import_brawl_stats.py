"""Liest die Grundwerte aller Brawler von brawlplanet.com (eine Seite je Brawler, Daten aus den Spieldateien laut Seite) und trägt sie in src/brawlers.json ein.

  .venv/bin/python tools/import_brawl_stats.py            # laden und eintragen
  .venv/bin/python tools/import_brawl_stats.py --dry-run  # nur anzeigen
  .venv/bin/python tools/import_brawl_stats.py --from-dir ordner   # bereits geladene HTML-Dateien (list.html + <slug>.html) lesen

Felder (Herkunft 'web'): speed (Kacheln/s = Spieleinheiten / 300), speed_units, base_hp (Stufe 1), base_attack (Stufe 1), range (Kacheln, nur wenn
abweichend und noch keine 'game'-Herkunft), reload (s). Leben/Schaden auf Stufe 11 stehen schon aus dem Spiel in hp/damage; Stufe 1 -> 11 ist
+10 % je Stufe des Stufe-1-Werts (Faktor 2,0): so lässt sich prüfen, ob die Internetwerte zu den im Spiel gelesenen passen."""
import argparse
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
import brawlers                                                    # noqa: E402

SITE = 'https://www.brawlplanet.com'
LIST_PAGE = SITE + '/tier-list/base_movement_speed'                # enthält Links auf alle Brawler-Seiten und zeigt das Tempo je Stufe exakt
UNITS_PER_TILE = 300.0                                             # 800 Einheiten = 2,67 Kacheln/s (brawltime.ninja: Shelly 2.67 tiles/s)
TIERS = set('SABCDEF')
DELAY_S = .4                                                       # Pause zwischen Seitenaufrufen (freundlich zur Webseite)


def get(url, folder=None, name=None):
    if folder:
        return (Path(folder) / name).read_text()
    r = subprocess.run(['curl', '-sL', '-m', '30', '--fail', '-A', 'Mozilla/5.0', url], capture_output=True)   # curl: nutzt die Zertifikate des Systems (Pythons eigene fehlen hier)
    if r.returncode != 0:
        raise RuntimeError(f'curl {r.returncode} für {url}')
    return r.stdout.decode('utf-8', 'replace')


def text_lines(page_html):
    body = page_html[page_html.index('<body'):]
    body = re.sub(r'<script.*?</script>|<style.*?</style>', '', body, flags=re.S)
    return [l.strip() for l in html.unescape(re.sub(r'<[^>]+>', '\n', body)).split('\n') if l.strip()]


def slugs_from(page_html):
    """Brawler-Namen und Seiten-Kürzel aus den Links der Listenseite: {Name: slug}."""
    out = {}
    for m in re.finditer(r'<a title="([^"]+)"[^>]*href="/brawlers/([^"/?#]+)"', page_html):
        out[html.unescape(m.group(1))] = m.group(2)
    return out


def _num(t):
    m = re.search(r'\d[\d,]*\.?\d*', t)
    return float(m.group(0).replace(',', '')) if m else None


def parse_brawler_page(page_html):
    """Grundwerte (Stufe 1, aus den Spieldateien laut Seite) einer Brawler-Seite: base_hp, base_attack, range, reload, speed_units + Beschreibungen."""
    lines = text_lines(page_html)
    out = {}
    labels = {'Health': 'base_hp', 'Attack': 'base_attack', 'Attack Range': 'range', 'Reload Speed': 'reload', 'Movement Speed': 'speed_units'}
    try:
        start = next(i for i, l in enumerate(lines) if l.endswith('Abilities & Stats'))
    except StopIteration:
        return out
    i = start + 1
    while i < len(lines) - 1 and len(out) < len(labels):
        if lines[i] in labels and labels[lines[i]] not in out:
            v = _num(lines[i + 1])
            if v is not None:
                out[labels[lines[i]]] = v
                i += 2
                continue
        i += 1
    for j, l in enumerate(lines[start:start + 80]):                # Beschreibung des Hauptangriffs / Supers (Hinweise auf Mauern, Werfen …)
        if l in ('Attack', 'Super') and j + 2 < len(lines[start:]) and l + '_text' not in out:
            seg = lines[start + j + 1:start + j + 4]
            if len(seg) >= 2 and not re.fullmatch(r'[\d.,]+( tiles| s)?', seg[0]):
                out[l.lower() + '_text'] = seg[1]
    return out


def collect(folder=None, limit=None):
    """Alle Brawler laden: {Name: Werte}. folder: bereits gespeicherte Seiten (listen.html + <slug>.html), sonst aus dem Netz."""
    slugs = slugs_from(get(LIST_PAGE, folder, 'list.html'))
    data = {}
    for n, (name, slug) in enumerate(sorted(slugs.items())):
        if limit and n >= limit:
            break
        try:
            page = get(f'{SITE}/brawlers/{slug}', folder, f'{slug}.html')
        except Exception as exc:
            print(f'  {name}: {exc}', file=sys.stderr)
            continue
        vals = parse_brawler_page(page)
        if vals:
            data[name] = vals
        if not folder:
            time.sleep(DELAY_S)
    return data


RANGE_TOLERANCE = .2                                               # Kacheln: kleinere Abweichungen sind nur Rundung (Webseite: eine Nachkommastelle)


def apply_web_ranges(db):
    """Wo die Reichweite der Webseite (Hauptangriff) deutlich von der Liste abweicht, gilt die Webseite; die alte Zahl bleibt als range_list."""
    changed = []
    for key, e in db.items():
        rw = e.get('range_web')
        if rw is None or abs(e['range'] - rw) <= RANGE_TOLERANCE:
            continue
        e.setdefault('range_list', e['range'])
        e['range'] = rw
        e.setdefault('sources', {})['range'] = 'web'
        changed.append(key)
    return changed


def merge(web, db):
    """Internetwerte in die Datenbank einarbeiten. Rückgabe (aktualisiert, unbekannte Namen)."""
    upd, unknown = [], []
    for name, v in web.items():
        key = brawlers.find(name, .9)
        if key is None or key not in db:
            unknown.append(name)
            continue
        e = db[key]
        src = e.setdefault('sources', {})
        if 'speed_units' in v:
            e['speed_units'] = int(v['speed_units'])
            e['speed'] = round(v['speed_units'] / UNITS_PER_TILE, 2)
            src['speed'] = 'web'
        if 'base_hp' in v:
            e['base_hp'] = int(v['base_hp'])
            src['base_hp'] = 'web'
        if 'base_attack' in v:
            e['base_attack'] = int(v['base_attack'])
            src['base_attack'] = 'web'
        if 'reload' in v:
            e['reload'] = v['reload']
            src['reload'] = 'web'
        if 'range' in v:
            e['range_web'] = v['range']                              # die Reichweite aus der Liste vom 15.11. bleibt maßgeblich; Webwert zum Vergleichen
        for k in ('attack_text', 'super_text'):
            if v.get(k):
                e[k] = v[k]
        upd.append(key)
    return upd, unknown


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--from-dir')
    ap.add_argument('--limit', type=int)
    a = ap.parse_args(argv)
    web = collect(a.from_dir, a.limit)
    path = brawlers.PATH
    data = json.loads(path.read_text())
    upd, unknown = merge(web, data['brawlers'])
    ranges_changed = apply_web_ranges(data['brawlers'])
    if ranges_changed:
        print('Reichweite nach Webseite:', ', '.join(f"{data['brawlers'][k]['name']} {data['brawlers'][k]['range_list']}->{data['brawlers'][k]['range']}" for k in ranges_changed))
    print(f'{len(web)} Brawler gelesen, {len(upd)} eingetragen, unbekannt: {unknown}')
    if not a.dry_run:
        data['updated'] = time.strftime('%Y-%m-%d')
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + '\n')
        print('->', path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
