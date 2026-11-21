"""Ground-truth numbers from the game data (data/game/*.json, extracted from the app by tools/extract_game_data.py).

    gamedata.brawler('Pierce') -> dict(range, projectile_speed, projectile_radius, lob, ammo, speed, hp, super_range, super_lob, ...)
    gamedata.brawl_ball()     -> mode + ball parameters (kick range 8, super kick 12, ball speed 8.33 tiles/s, respawn 7 s, ...)

Returns {} when the data folder is missing (the bot then falls back to src/brawlers.json / src/ability_profiles.json)."""
import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / 'data' / 'game'


@lru_cache(maxsize=None)
def _chars():
    try:
        return json.loads((DATA / 'characters.json').read_text()).get('brawlers', {})
    except (OSError, ValueError):
        return {}


def _key(name):
    if not name:
        return None
    n = str(name).strip().lower()
    chars = _chars()
    if n in chars:
        return n
    import brawlers
    k = brawlers.find(name)
    return k if k in chars else None


@lru_cache(maxsize=256)
def brawler(name):
    k = _key(name)
    if not k:
        return {}
    c = _chars()[k]
    w, s = c.get('weapon') or {}, c.get('super') or {}
    wp = (w.get('projectiles') or [{}])[0]
    sp = (s.get('projectiles') or [{}])[0]
    out = dict(range=w.get('range_tiles'), ammo=w.get('ammo'), bullets=w.get('bullets_per_attack'),
               projectile_speed=wp.get('speed_tiles_s'), projectile_radius=wp.get('radius_tiles'), lob=bool(wp.get('lob')),
               pierce=bool(wp.get('pierce_characters') or wp.get('pierce')), speed=c.get('speed_tiles_s'), hp=c.get('hitpoints_power11'),
               radius=c.get('collision_radius_tiles'), super_range=s.get('range_tiles'), super_lob=bool(sp.get('lob')),
               super_projectile_speed=sp.get('speed_tiles_s'), cls=c.get('class'), internal=c.get('internal_name'))
    return {k2: v for k2, v in out.items() if v is not None}


@lru_cache(maxsize=1)
def brawl_ball():
    try:
        d = json.loads((DATA / 'brawl_ball.json').read_text())
        return dict(mode=d.get('mode', {}), ball=d.get('ball', {}))
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=None)
def _rules():
    try:
        return json.loads((DATA / 'rules.json').read_text()).get('rules', {})
    except (OSError, ValueError):
        return {}


MODE_IDS = {'brawlball': 'BrawlBall', 'ball': 'BrawlBall', 'gemgrab': 'GemGrab', 'juwelenjagd': 'GemGrab', 'heist': 'Heist',
            'tresorraub': 'Heist', 'bounty': 'Bounty', 'kopfgeld': 'Bounty', 'knockout': 'Knockout', 'hotzone': 'KingOfHill',
            'heissezone': 'KingOfHill', 'heisszone': 'KingOfHill', 'showdown': 'Showdown', 'wipeout': 'Deathmatch', 'siege': 'Siege',
            'payload': 'Payload'}


def mode_id(mode):
    n = ''.join(ch for ch in str(mode or '').lower() if ch.isalnum())
    return MODE_IDS.get(n, mode or 'BrawlBall')


def respawn_s(mode='Brawl Ball'):
    """Seconds a taken-down player stays out (rules.json respawn.per_mode_s; None = no respawn in this mode, e.g. Knockout)."""
    per = ((_rules().get('respawn') or {}).get('per_mode_s') or {})
    mid = mode_id(mode)
    if mid in per:
        return per[mid]
    return 7.0 if not per else per.get('BrawlBall', 7.0)


def spawn_protection_s():
    return float((((_rules().get('respawn') or {}).get('spawn_protection') or {}).get('value')) or 3.0)
