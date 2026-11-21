"""Kennzahlen aus echten Spielen (Phase 0): Aufzeichnungen (logs/replays/*.jsonl.gz) und Spielprotokolle (logs/games/*.json) auswerten.

  .venv/bin/python tools/replay_metrics.py                       # alle Aufzeichnungen/Spiele
  .venv/bin/python tools/replay_metrics.py --since 20261118-1700 # nur ab diesem Zeitpunkt (Dateiname/Zeitstempel)
  .venv/bin/python tools/replay_metrics.py --last 40 --json      # die letzten 40 Aufzeichnungen, maschinenlesbar

Kennzahlen (je Takt = eine Entscheidung des Bots):
  ball_jump_pct      Ball springt zwischen zwei Takten > 60 px (1448er Bild) – meist Erkennungsfehler (echte Schüsse sind seltener)
  ball_teleport_pct  Ball springt weg und im nächsten Takt zurück (A-B-A) – sicher ein Fehlgriff
  action_switch_hz   Wechsel der Aktion (flucht, ball holen …) pro Sekunde – hoch = unentschlossen
  reversal_hz        Laufrichtung kehrt sich zwischen zwei Takten um (> 107°) pro Sekunde – Zappeln
  stuck_per_min      Festhänge-Ereignisse pro Minute
  enemy_flicker_pct  Gegnerzahl ändert sich zwischen zwei Takten
  decision_hz        Entscheidungen pro Sekunde
Spiele: Siege/Niederlagen, Tore, Takedowns/Tode des eigenen Spielers."""
import argparse
import collections
import glob
import gzip
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W, H = 1448.0, 664.0
JUMP_PX = 60.0
TICK_MAX = .2                     # Takte, die weiter auseinander liegen, zählen nicht als 'aufeinanderfolgend' (tot, Pause)


def _px(a, b):
    return math.hypot((a['x'] - b['x']) * W, (a['y'] - b['y']) * H)


def load_rows(path):
    rows, meta = [], None
    opener = gzip.open if str(path).endswith('.gz') else open
    try:
        with opener(path, 'rt') as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    break                                   # abgebrochene letzte Zeile (Aufzeichnung lief noch)
                if 'meta' in r:
                    meta = r['meta']
                else:
                    rows.append(r)
    except (OSError, EOFError):
        pass
    return meta, rows


def replay_stats(rows):
    s = collections.Counter()
    for a, b in zip(rows, rows[1:]):
        dt = b['t'] - a['t']
        if not (0 < dt < TICK_MAX):
            continue
        s['pairs'] += 1
        s['time'] += dt
        A, B = a['tr'].get('ball'), b['tr'].get('ball')
        if A and B:
            s['ball_pairs'] += 1
            if _px(A, B) > JUMP_PX:
                s['ball_jumps'] += 1
        da, db = a.get('d') or {}, b.get('d') or {}
        if (da.get('why') or '').split(' ')[0] != (db.get('why') or '').split(' ')[0]:
            s['switches'] += 1
        ma, mb = da.get('move'), db.get('move')
        if ma and mb:
            if math.cos(math.atan2(ma[1], ma[0]) - math.atan2(mb[1], mb[0])) < -.3:
                s['reversals'] += 1
        if len(a['tr'].get('enemies') or []) != len(b['tr'].get('enemies') or []):
            s['enemy_flicker'] += 1
        if db.get('shoot'):
            s['shots'] += 1
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        A, B, C = (x['tr'].get('ball') for x in (a, b, c))
        if A and B and C and c['t'] - a['t'] < 2 * TICK_MAX:
            s['ball_triples'] += 1
            if _px(A, B) > 80 and _px(B, C) > 80 and _px(A, C) < 40:
                s['ball_teleports'] += 1
    s['stuck'] = sum(1 for r in rows if r.get('stuck'))
    s['ticks'] = len(rows)
    return s


def summarize(total):
    t = max(total['time'], 1e-6)
    pct = lambda a, b: round(100.0 * total[a] / max(1, total[b]), 1)
    return dict(ticks=total['ticks'], minutes=round(t / 60, 1), decision_hz=round(total['pairs'] / t, 1),
                ball_jump_pct=pct('ball_jumps', 'ball_pairs'), ball_teleport_pct=pct('ball_teleports', 'ball_triples'),
                action_switch_hz=round(total['switches'] / t, 2), reversal_hz=round(total['reversals'] / t, 2),
                stuck_per_min=round(total['stuck'] / (t / 60), 2), enemy_flicker_pct=pct('enemy_flicker', 'pairs'),
                shot_pct=pct('shots', 'pairs'))


def _stamp(name):
    m = re.search(r'(\d{8}-\d{6})', name)
    return m.group(1) if m else ''


def game_stats(since='', player=None):
    out = collections.Counter()
    seen = set()
    for f in sorted(glob.glob(str(ROOT / 'logs' / 'games' / '*.json'))):
        if _stamp(Path(f).name) < since:
            continue
        try:
            g = json.load(open(f, encoding='utf-8'))
        except (OSError, ValueError):
            continue
        st = g.get('stats') or {}
        key = (st.get('tore_blau'), st.get('tore_rot'), json.dumps(st.get('players'), sort_keys=True))
        if key in seen:                                     # dasselbe Ergebnisbild mehrfach gespeichert
            continue
        seen.add(key)
        res = str(g.get('ergebnis') or '').upper()
        out['games'] += 1
        out['wins' if 'SIEG' in res else 'draws' if 'UNENTSCHIEDEN' in res else 'losses'] += 1
        if isinstance(st.get('tore_blau'), int) and isinstance(st.get('tore_rot'), int):
            out['goals_for'] += st['tore_blau']
            out['goals_against'] += st['tore_rot']
        name = player or ''
        for p in st.get('players') or []:
            if name and _norm(p.get('name')) == _norm(name) or (not name and p.get('team') == 'blau' and _similar(p.get('name'), _settings_name())):
                out['takedowns'] += p.get('takedowns') or 0
                out['deaths'] += p.get('tode') or 0
                out['with_me'] += 1
                break
    if out['games']:
        out = dict(out)
        out['win_pct'] = round(100.0 * out['wins'] / out['games'], 1)
        if out.get('with_me'):
            out['takedowns_per_game'] = round(out['takedowns'] / out['with_me'], 2)
            out['deaths_per_game'] = round(out['deaths'] / out['with_me'], 2)
    return dict(out)


def _norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s or '').lower())


def _similar(a, b):
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return False
    return a == b or (len(a) == len(b) and sum(x != y for x, y in zip(a, b)) <= 1)        # OCR: 21Suspect / Z1Suspect


_NAME = None


def _settings_name():
    global _NAME
    if _NAME is None:
        try:
            _NAME = json.load(open(ROOT / 'settings.json')).get('player_name') or ''
        except (OSError, ValueError):
            _NAME = ''
    return _NAME


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--since', default='', help='Zeitstempel JJJJMMTT-HHMMSS (Präfix genügt), ältere Dateien auslassen')
    ap.add_argument('--last', type=int, default=0, help='nur die letzten N Aufzeichnungen')
    ap.add_argument('--json', action='store_true')
    ap.add_argument('files', nargs='*', help='bestimmte Aufzeichnungen statt logs/replays')
    a = ap.parse_args(argv)
    files = a.files or sorted(glob.glob(str(ROOT / 'logs' / 'replays' / '*.jsonl*')))
    files = [f for f in files if _stamp(Path(f).name) >= a.since]
    if a.last:
        files = files[-a.last:]
    total = collections.Counter()
    for f in files:
        _meta, rows = load_rows(f)
        total.update(replay_stats(rows))
    out = dict(replays=len(files), play=summarize(total), games=game_stats(a.since))
    if a.json:
        print(json.dumps(out, indent=1))
    else:
        print(f"{out['replays']} Aufzeichnungen")
        for k, v in out['play'].items():
            print(f'  {k:18s} {v}')
        print('Spiele')
        for k, v in out['games'].items():
            print(f'  {k:18s} {v}')
    return out


if __name__ == '__main__':
    main()
