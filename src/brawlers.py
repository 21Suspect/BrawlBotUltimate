"""Brawler-Datenbank (src/brawlers.json): Reichweite, ob der Angriff über Mauern fliegt, Leben/Schaden/Klasse/Seltenheit (vom iPhone gelesen).

  brawlers.get('Bull')            -> dict mit allen Feldern (unbekannter Name: Standardwerte)
  brawlers.attack_range('Bull')   -> Reichweite in Kacheln
  brawlers.shoots_over_walls('Tick')  -> True bei geworfenen Angriffen (Mauern blockieren sie nicht)
  brawlers.names()                -> alle Namen in Anzeigeschreibweise

Jedes Feld hat unter `sources` eine Herkunft: 'list' (Reichweitenliste), 'game' (im Spiel gelesen/getestet) oder 'guess' (Schätzung)."""
import difflib
import functools
import json
import re
from pathlib import Path

PATH = Path(__file__).resolve().parent / 'brawlers.json'
DEFAULT_RANGE = 7.0
DEFAULTS = dict(name=None, range=DEFAULT_RANGE, over_walls=False, hp=None, damage=None, power=None, speed=None)

_db = None


def _load():
    global _db
    if _db is None:
        try:
            _db = json.loads(PATH.read_text())['brawlers']
        except (OSError, ValueError, KeyError):
            _db = {}
    return _db


def reload():
    global _db
    _db = None
    return _load()


def key(name):
    return str(name or '').strip().lower()


def get(name):
    """Alle Daten eines Brawlers (Groß-/Kleinschreibung egal); unbekannter Name -> Standardwerte mit known=False."""
    e = _load().get(key(name))
    if e is None:
        return dict(DEFAULTS, name=str(name or ''), known=False, sources={})
    return dict(DEFAULTS, **e, known=True)


def attack_range(name):
    return get(name)['range']


def shoots_over_walls(name):
    return bool(get(name)['over_walls'])


def names(include_unavailable=False):
    """Namen in Anzeigeschreibweise; Brawler, die im Spiel nicht gefunden wurden (in_game=False), nur auf Wunsch."""
    return sorted((e['name'] for e in _load().values() if include_unavailable or e.get('in_game') is not False), key=str.lower)


def all_keys():
    return list(_load())


def _squash(text):
    return re.sub(r'[^a-z0-9]', '', str(text or '').lower())


@functools.lru_cache(maxsize=512)
def find(text, min_ratio=.85):
    """Brawler-Schlüssel zu einem gelesenen Namen (z. B. 'JAE-YONG', 'L PRIMO' vom Texterkenner); None, wenn nichts passt."""
    want = _squash(text)
    if not want:
        return None
    best, score = None, 0.0
    for k in _load():
        sq = _squash(k)
        if sq == want:
            return k
        r = difflib.SequenceMatcher(None, sq, want).ratio()
        if r > score:
            best, score = k, r
    return best if score >= min_ratio else None


# ---- Bereinigung von Texterkennungs-Ergebnissen (Detailseite) ----------------------------------------------------------------
CLASSES = ('Damage Dealer', 'Schütze', 'Tank', 'Assassine', 'Artillerie', 'Kontrolle', 'Unterstützer')
RARITIES = ('selten', 'superselten', 'episch', 'mythisch', 'legendär', 'ultra', 'chromatisch', 'starter')


def clean_class(raw):
    """Klasse in Normalschreibweise. Vor dem Wort steht oft ein Symbol, das der Texterkenner als Buchstabe liest ('otank', 'hunterstützer')."""
    w = _squash(raw)
    if not w:
        return None
    for c in CLASSES:
        k = _squash(c)
        if w.endswith(k) or difflib.SequenceMatcher(None, w, k).ratio() >= .8:
            return c
    return None


def clean_rarity(raw):
    """Seltenheit in Normalschreibweise ('aythisch' -> 'mythisch', 'ersterbrawler' -> 'starter'); None, wenn nichts passt."""
    w = _squash(raw)
    if len(w) < 4:
        return None
    if 'erster' in w:
        return 'starter'
    best = max(RARITIES, key=lambda r: difflib.SequenceMatcher(None, w, _squash(r)).ratio())
    return best if difflib.SequenceMatcher(None, w, _squash(best)).ratio() >= .6 else None
