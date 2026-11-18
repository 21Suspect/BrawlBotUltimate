"""Spielprotokolle: nach jedem Spiel die Statistik-Tabelle (Knopf STATS) auslesen und zusammen mit Bot-Einstellungen und
dem Verlauf der Entscheidungen in logs/games/ ablegen (zum späteren Fehlersuchen).

Pro Spiel: logs/games/<Zeit>.json + <Zeit>.jpg (Bild der Statistik) und eine Zeile in logs/games/summary.log."""
import json
import re
import time
from pathlib import Path

import cv2

GAMES = Path(__file__).resolve().parent.parent / 'logs' / 'games'
COLS = (.183, .297, .411, .590, .704, .818)           # Spaltenmitten der 6 Spieler (links: eigenes Team, rechts: Gegner)
ROWS = (('takedowns_tode', .58), ('schaden', .65), ('heilung', .72), ('wert4', .79), ('tore', .855))   # Zeilenmitten
# wert4 = Zeile mit dem Stern-Symbol (in der Tabelle unbenannt)


def _centre(t):
    return t[1] + t[3] / 2, t[2] + t[4] / 2


def parse_stats(texts, image=None):
    """Liest die Statistik-Tabelle aus OCR-Texten [(text,x,y,w,h)]. Zellen, die die Texterkennung nicht liefert (oft 0), bleiben None."""
    out = dict(title=None, mode=None, map=None, players=[])
    for t in texts:
        cx, cy = _centre(t)
        s = t[0].strip()
        if cy < .12 and cx < .35 and re.match(r'(?i)(niederlage|sieg|unentschieden|defeat|victory|draw)', s):
            out['title'] = s
        elif cy < .05 and .35 < cx < .65:
            out['mode'] = s
        elif .05 <= cy < .12 and .35 < cx < .65:
            out['map'] = s
    players = [dict(team='blau' if i < 3 else 'rot', name=None, **{k: None for k, _ in ROWS}) for i in range(6)]
    for t in texts:
        cx, cy = _centre(t)
        s = t[0].strip()
        col = min(range(6), key=lambda i: abs(COLS[i] - cx))
        if abs(COLS[col] - cx) > .06:
            continue
        if .43 < cy < .48:
            players[col]['name'] = s
            continue
        row = min(ROWS, key=lambda r: abs(r[1] - cy))
        if abs(row[1] - cy) > .035:
            continue
        key = row[0]
        if key == 'takedowns_tode':
            m = re.match(r'(\d+)\s*[/|\\]\s*(\d+)', s)
            if m:
                players[col]['takedowns'], players[col]['tode'] = int(m.group(1)), int(m.group(2))
        elif re.fullmatch(r'\d+', s):
            players[col][key] = int(s)
    for p in players:
        p.pop('takedowns_tode', None)
    if image is not None:                                   # Kills/Tode, die als Ganzes nicht lesbar waren (oft '3/0' in zwei Teilen): Zelle vergrößert nachlesen
        for i, p in enumerate(players):
            if p.get('takedowns') is None and p.get('name'):
                tt = _cell_takedowns(image, COLS[i])
                if tt:
                    p['takedowns'], p['tode'] = tt
    if image is not None:                                   # Lücken (kleine Ziffern auf Goldgrund, 0) einzeln vergrößert nachlesen
        out['nachgelesen'] = []
        for i, p in enumerate(players):
            for key, ry in ROWS:
                k = 'takedowns' if key == 'takedowns_tode' else key
                if p.get(k) is None and key != 'takedowns_tode':
                    v = _cell_number(image, COLS[i], ry)
                    p[k] = 0 if v is None else v          # nichts lesbar: auf dunklem Grund heißt das fast immer 0
                    out['nachgelesen'].append(f'{p.get("name") or i}:{key}={p[k]}')
    out['players'] = players
    out['tore_blau'] = sum(p['tore'] or 0 for p in players[:3])
    out['tore_rot'] = sum(p['tore'] or 0 for p in players[3:])
    return out


def _cell_number(image, cx, cy, hw=.05, hh=.035):
    """Ziffern in einer Tabellenzelle: Ausschnitt 4-fach vergrößert und einzeln gelesen (None = nichts erkannt)."""
    from navigator import ocr
    h, w = image.shape[:2]
    x0, x1, y0, y1 = int((cx - hw) * w), int((cx + hw) * w), int((cy - hh) * h), int((cy + hh) * h)
    crop = cv2.resize(image[max(0, y0):y1, max(0, x0):x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    nums = [t[0].strip() for t in ocr(crop) if re.fullmatch(r'\d+', t[0].strip())]
    return int(nums[0]) if nums else None


def _player_name():
    """Eigener Spielername (settings.json: player_name), um die eigene Zeile in der Tabelle zu finden."""
    try:
        return json.loads((GAMES.parent.parent / 'settings.json').read_text()).get('player_name')
    except (OSError, ValueError):
        return None


def write_game(stats, image, cfg=None, trace=None, extra=None):
    """Legt das Protokoll eines Spiels ab. Gibt den Pfad der JSON-Datei zurück."""
    GAMES.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    rec = dict(zeit=time.strftime('%Y-%m-%d %H:%M:%S'), stats=stats, bot=cfg or {}, **(extra or {}), verlauf=trace or [])
    path = GAMES / f'{stamp}.json'
    path.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    if image is not None:
        cv2.imwrite(str(GAMES / f'{stamp}.jpg'), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    own = _player_name()
    me = [p for p in (stats or {}).get('players', [])[:3] if p.get('name') and (same_name(p['name'], own) if own else not p['name'].lower().startswith('bot'))]
    line = f'{rec["zeit"]}  {stats.get("title")}  {stats.get("mode")} / {stats.get("map")}  Tore {stats.get("tore_blau", "?")}:{stats.get("tore_rot", "?")}'
    if me:
        line += f'  ich: {me[0].get("takedowns")}/{me[0].get("tode")} Schaden {me[0].get("schaden")}'
    line += f'  Brawler {(cfg or {}).get("brawler")}  Entscheidungen {len(trace or [])}'
    with open(GAMES / 'summary.log', 'a') as f:
        f.write(line + '\n')
    return path


def _cell_takedowns(image, cx, ry=.58, hw=.06, hh=.04):
    """Zelle 'Takedowns/Tode' vergrößert lesen: '3/0', '3 / 0' oder zwei getrennte Zahlen nebeneinander. (takedowns, tode) oder None."""
    from navigator import ocr
    h, w = image.shape[:2]
    x0, x1, y0, y1 = int((cx - hw) * w), int((cx + hw) * w), int((ry - hh) * h), int((ry + hh) * h)
    crop = cv2.resize(image[max(0, y0):y1, max(0, x0):x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    crop = cv2.copyMakeBorder(crop, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    ts = sorted(ocr(crop), key=lambda t: t[1])
    joined = ' '.join(t[0].strip() for t in ts)
    m = re.search(r'(\d+)\s*[/|\\]\s*(\d+)', joined)
    if m:
        return int(m.group(1)), int(m.group(2))
    nums = re.findall(r'\d+', joined)
    if len(nums) == 2:
        return int(nums[0]), int(nums[1])
    return None


def same_name(a, b, ratio=.75):
    """Spielername wie im Spiel gelesen (OCR-Fehler wie 'Z1Suspect' statt '21Suspect')."""
    import difflib
    a, b = re.sub(r'\W', '', str(a or '')).lower(), re.sub(r'\W', '', str(b or '')).lower()
    return bool(a and b) and (a == b or difflib.SequenceMatcher(None, a, b).ratio() >= ratio)
