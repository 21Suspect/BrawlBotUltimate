"""Brawler-Datenbank (src/brawlers.json): Reichweite, ob der Angriff über Mauern fliegt, Leben/Schaden/Klasse/Seltenheit (vom iPhone gelesen).

  brawlers.get('Bull')            -> dict mit allen Feldern (unbekannter Name: Standardwerte)
  brawlers.attack_range('Bull')   -> Reichweite in Kacheln
  brawlers.shoots_over_walls('Tick')  -> True bei geworfenen Angriffen (Mauern blockieren sie nicht)
  brawlers.names()                -> alle Namen in Anzeigeschreibweise

Jedes Feld hat unter `sources` eine Herkunft: 'list' (Reichweitenliste), 'game' (im Spiel gelesen/getestet) oder 'guess' (Schätzung)."""
import json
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


def names():
    return sorted((e['name'] for e in _load().values()), key=str.lower)


def all_keys():
    return list(_load())
