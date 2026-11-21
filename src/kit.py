"""Brawler knowledge base from the game files: what every attack, super and gadget really does (data/game attacks.json, supers.json,
gadgets_params.json, extracted from the app by tools/extract_game_data.py).

    kit.kit('Bull') -> dict(
        attack=dict(kind='cone', aim='direct', range=5.33, ammo=3, reload_s=1.6, projectile_speed=9.5, spread_deg=90, bullets=5,
                    damage=4400, pierce=False, over_walls=False, ...),
        super=dict(kind='dash_engage', aim='aimed', range=11.0, over_walls=False, breaks_walls=False, hits_to_super=10, use_when=[...]),
        gadgets=[dict(name='T-BONE MISSILE', category='damage', aim='aimed', cooldown_s=18.0, use_when=[...]), ...])

The vocabulary matches src/ability_profiles.json (planner.profile merges both: numbers and kinds from here, hand-written tactics notes
from there). Categories are derived from the skill types AND the item descriptions (e.g. Barley's HERBAL TONIC is a 'skill:Attack' in the
tables but heals allies). Returns {} for unknown brawlers or without the data folder."""
import json
import re
from functools import lru_cache

import gamedata

DATA = gamedata.DATA

SUPER_USE = {                      # when to fire which kind of super (planner._abilities conditions)
    'damage_aimed': ['enemy_in_range'],
    'damage_thrown': ['enemy_in_range'],
    'dash_engage': ['enemy_low_hp', 'engage'],
    'teleport': ['escape', 'engage'],
    'pull': ['enemy_in_range'],
    'spawn': ['enemy_in_range', 'defend_goal'],
    'buff': ['engage', 'under_fire'],
    'shield': ['under_fire'],
    'heal_team': ['self_low_hp', 'mates_near_fight'],
    'heal_self': ['self_low_hp'],
    'area_control': ['enemy_close', 'multiple_enemies'],
    'other': ['engage'],
}
SUPER_AVOID = {'dash_engage': ['self_low_hp']}
GADGET_USE = {
    'damage': ['enemy_in_range'],
    'control': ['enemy_in_range'],
    'next_attack': ['enemy_in_range'],
    'spawn': ['enemy_in_range'],
    'heal_self': ['self_low_hp'],
    'heal_team': ['self_low_hp', 'mates_near_fight'],
    'defense': ['under_fire'],
    'mobility': ['escape'],
    'other': ['engage'],
}


@lru_cache(maxsize=None)
def _load(name):
    try:
        return json.loads((DATA / f'{name}.json').read_text()).get('brawlers', {})
    except (OSError, ValueError):
        return {}


def _key(name):
    if not name:
        return None
    n = str(name).strip().lower()
    if n in _load('attacks'):
        return n
    import brawlers
    k = brawlers.find(name)
    return k if k in _load('attacks') else None


def _desc(d):
    return str(d.get('desc_en_resolved') or d.get('desc_en') or '').lower()


_HEAL = re.compile(r'\bheal(s|ing|ed)?\b|\brestor(es|e|ing)\b[^.]*\bhealth\b')
_DAMAGE = re.compile(r'\bdamag(e|es|ing)\b|\bdeal(s|ing)?\b')


def _heals(d):
    return bool(_HEAL.search(d))


def attack_kind(m):
    """attacks.json 'main' -> (kind, aim) in the ability_profiles vocabulary."""
    shape = set(m.get('shape') or [])
    rng = float(m.get('range_tiles') or 0)
    n = int(m.get('projectiles_per_attack') or 1)
    spread = float(m.get('spread_deg') or 0)
    if 'lob' in shape:
        return 'lob', 'lob'
    if 'area_around_self' in shape:
        return 'area', 'auto'
    if 'dash' in shape:
        return 'melee', 'direct'                     # jump/dash attack (Mico, Edgar ...): aim at the target, short reach
    if 'cone' in shape or (n >= 3 and spread >= 40):
        return 'cone', 'direct'
    if rng and rng <= 2.7:
        return 'melee', 'auto'
    if 'boomerang' in shape:
        return 'boomerang', 'lead'
    return 'projectile', 'lead'


def _attack(m):
    kind, aim = attack_kind(m)
    pj = (m.get('projectiles') or [{}])[0] or {}
    shape = set(m.get('shape') or [])
    n = int(m.get('projectiles_per_attack') or 1)
    dmg = m.get('damage_power11') or m.get('damage')
    out = dict(kind=kind, aim=aim, range=m.get('range_tiles'), ammo=m.get('ammo'), reload_s=m.get('reload_s'),
               projectile_speed=pj.get('speed_tiles_s'), projectile_radius=pj.get('radius_tiles'), spread_deg=m.get('spread_deg') or 0,
               bullets=n, damage=None if dmg is None else float(dmg) * n, pierce='pierce' in shape, over_walls=kind == 'lob',
               duration_s=m.get('attack_duration_s'), can_move=m.get('can_move_while_attacking', True), hold=bool(m.get('hold_to_shoot')),
               always_max_range=bool(m.get('always_max_range')), shape=sorted(shape))
    if m.get('dash'):
        out['dash'] = dict(m['dash'])
    return {k: v for k, v in out.items() if v is not None}


def super_kind(s):
    """supers.json entry -> (kind, aim, over_walls) in the ability_profiles vocabulary."""
    kinds = set(s.get('kind') or [])
    att = s.get('attack') or {}
    dash = att.get('dash') or {}
    d = _desc(s)
    heal = _heals(d) and not _DAMAGE.search(d)
    if 'special:FlyJump' in kinds:
        return 'dash_engage', 'thrown', True
    if 'dash' in kinds:
        jump = 'jump' in str(dash.get('type', '')).lower() or 'jump' in d or 'leap' in d
        return 'dash_engage', 'thrown' if jump else 'aimed', jump
    if 'grapple_pull' in kinds:
        return 'pull', 'aimed', False
    if 'special:Blink' in kinds or 'special:Portals' in kinds:
        return 'teleport', 'thrown', True
    if heal:
        return 'heal_team', 'aimed' if s.get('aimed') else 'self', False
    if 'summon' in kinds:
        return 'spawn', 'thrown' if 'lob' in kinds else 'aimed' if s.get('aimed') else 'self', 'lob' in kinds
    if kinds & {'special:Shield', 'special:ProjectileShield'}:
        return 'shield', 'self', False
    if kinds & {'self_buff', 'special:Invisibility', 'special:StatusEffect', 'special:AreaBuff', 'special:MountUp'} and \
            not kinds & {'single', 'pierce', 'cone', 'lob', 'explodes'}:
        return 'buff', 'self', False
    if 'area_around_self' in kinds:
        return 'area_control', 'auto', False
    if 'lob' in kinds:
        return 'damage_thrown', 'thrown', True
    if kinds & {'single', 'pierce', 'cone', 'burst', 'bounce', 'boomerang', 'explodes', 'area'}:
        return 'damage_aimed', 'aimed' if s.get('aimed') is not False else 'auto', False
    return 'other', 'auto', False


def _super(s):
    kind, aim, over = super_kind(s)
    att = s.get('attack') or {}
    dash = att.get('dash') or {}
    rng = s.get('range_tiles') or att.get('range_tiles') or dash.get('distance_tiles')
    ch = s.get('charge') or {}
    return dict(kind=kind, aim=aim, over_walls=over, range=rng, breaks_walls=bool(s.get('breaks_walls')),
                hits_to_super=ch.get('hits_to_super_assumed'), name=s.get('name_en'), name_de=s.get('name_de'),
                use_when=list(SUPER_USE.get(kind, ['enemy_in_range'])), avoid_when=list(SUPER_AVOID.get(kind, [])),
                damage=att.get('damage_power11'))


def gadget_category(g):
    t = str(g.get('type') or '')
    d = _desc(g)
    allies = any(w in d for w in ('allies', 'ally', 'teammate', 'friendly'))
    if _heals(d) and allies:
        return 'heal_team'
    if _heals(d) or t in ('heal', 'consume_fish_heal', 'heal_damage_taken', 'heal_attached_and_self'):
        return 'heal_self'
    if t in ('dash', 'jump', 'dive', 'teleport_to_pet', 'skill:Attack:LeapJump') or t.startswith('skill:Charge') or \
            any(w in d for w in ('dashes', 'dash ', 'jumps', 'leaps', 'teleport')):
        return 'mobility'
    if t in ('consumable_shield', 'cocoon_self', 'invisible', 'shield_based_on_move_speed', 'return_damage', 'rewind', 'kill_projectile') or \
            any(w in d for w in ('shield', 'invulnerab', 'invisible', 'damage reduction', 'reduces damage')):
        return 'defense'
    if t in ('spawn', 'turret_barrage', 'promote_minion') or any(w in d for w in ('spawns', 'summons', 'turret', 'cover to teammates')):
        return 'spawn'
    if t == 'next_attack_change':
        return 'next_attack'
    if any(w in d for w in ('slow', 'stun', 'pull', 'knock', 'push', 'silence', 'blind')):
        return 'control'
    if 'damage' in d or t.startswith('skill:Attack') or t in ('repeat_shot', 'spin_shoot', 'deal_dot_insta', 'skill:AimableArea'):
        return 'damage'
    return 'other'


def _gadget(g):
    cat = gadget_category(g)
    sk = g.get('skill') or {}
    return dict(name=g.get('en'), name_de=g.get('de'), type=g.get('type'), category=cat, aim='aimed' if g.get('aimed') else 'self',
                cooldown_s=g.get('cooldown_s'), range=sk.get('range_tiles') or g.get('range_tiles_if_subtiles'),
                use_when=list(GADGET_USE.get(cat, ['engage'])), desc=g.get('desc_en_resolved'))


@lru_cache(maxsize=256)
def kit(name):
    k = _key(name)
    if not k:
        return {}
    a = (_load('attacks').get(k) or {}).get('main') or {}
    s = _load('supers').get(k) or {}
    g = (_load('gadgets_params').get(k) or {}).get('gadgets') or []
    return dict(key=k, attack=_attack(a) if a else {}, super=_super(s) if s else {}, gadgets=[_gadget(x) for x in g])


def norm_name(n):
    return ''.join(ch for ch in str(n or '').lower() if ch.isalnum())


def by_super_name(text):
    """Brawler key from the super's name as shown on the brawler screen (German or English, OCR-tolerant), e.g. 'AUS DEM JENSEITS' ->
    'juju'. Far more reliable than reading the stylised brawler name (live: JUJU was read as 'XJJ' and as 'MINA')."""
    import difflib
    n = norm_name(text)
    if len(n) < 4:
        return None
    best, best_r = None, 0.0
    for k, s in _load('supers').items():
        for cand in (s.get('name_de'), s.get('name_en')):
            c = norm_name(cand)
            if not c:
                continue
            r = difflib.SequenceMatcher(None, n, c).ratio()
            if r > best_r:
                best, best_r = k, r
    return best if best_r >= .78 else None
