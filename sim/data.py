"""Game data for the simulator: loads data/game/*.json (extracted from the app, see data/game/README.md) and turns one brawler
into a compact, simulator-ready spec (BrawlerSpec with AttackSpec / ProjSpec / SummonSpec).

Everything here is read from the data; where a value is missing a documented default is used (marked `est` in the field
comments and listed in sim/README.md). Units after conversion: tiles, seconds, hit points at power 11 (= 2x power 1)."""
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'game'
PROFILES = ROOT / 'src' / 'ability_profiles.json'
UNITS_PER_TILE = 300.0
POWER11 = 2.0                    # units.json power11_multiplier (hp and damage)

DEFAULT_PROJ_RADIUS = 0.1        # est: projectiles without Radius (e.g. Shelly pellets) - target collision radius does most of the work
DEFAULT_RELOAD_S = 1.6           # est: skills without RechargeTime (Pierce reloads by shells in the game)
LOB_MIN_T, LOB_MAX_T = .45, 1.1  # est: flight time window of lobbed projectiles (data speed with gravity/constant fly time is hard to map)
DEFAULT_GADGET_COOLDOWN_TICKS = 200  # est: gadgets without accessory Cooldown (10 s)
MELEE_CONE_DEG = 90.0            # est: weapons without projectiles hit enemies in this cone within range (Trunk, Frank-like swings)


@lru_cache(maxsize=None)
def load(name):
    """data/game/<name>.json (cached). Optional files (attacks.json, supers.json, rules.json from the data agent) -> {} if absent."""
    p = DATA / f'{name}.json'
    if not p.exists():
        return {}
    return json.loads(p.read_text())


@lru_cache(maxsize=None)
def raw(name):
    """data/game/raw/<name>.json as a dict Name -> record."""
    p = DATA / 'raw' / f'{name}.json'
    if not p.exists():
        return {}
    return {r.get('Name'): r for r in json.loads(p.read_text()) if isinstance(r, dict)}


@lru_cache(maxsize=None)
def profiles():
    try:
        return json.loads(PROFILES.read_text()).get('brawlers', {})
    except (OSError, ValueError):
        return {}


def brawlers():
    return load('characters')['brawlers']


def brawler_keys():
    return sorted(brawlers())


def find_key(name):
    """'Jae-Yong' / 'JAE-YONG' / 'jae-yong' / 'el primo' -> characters.json key, or None."""
    if not name:
        return None
    sq = lambda s: ''.join(ch for ch in str(s).lower() if ch.isalnum())
    want = sq(name)
    for k, v in brawlers().items():
        if sq(k) == want or sq(v.get('name_en')) == want or sq(v.get('name_de')) == want:
            return k
    return None


# ---- specs -----------------------------------------------------------------------------------------------------------------
@dataclass
class AreaSpec:
    radius: float                 # tiles
    time_s: float
    kind: str = 'Damage'          # Damage / Dot / StatusEffect / BulletExplosion ...
    damage: float = 0.0           # power 11, per application (0 -> use the projectile damage)
    slow: float = 0.0             # speed reduction 0..1 for enemies inside (status 'Slow'-like effects, est 0.3)
    pushback: float = 0.0         # tiles
    destroys: bool = False        # DestroysEnvironment: breaks destructible walls/bushes inside the radius


@dataclass
class ProjSpec:
    name: str
    speed: float                  # tiles/s
    radius: float                 # tiles
    lob: bool = False             # Indirect: flies over walls, lands at the aimed spot
    pierce_chars: bool = False
    pierce_walls: bool = False    # PiercesEnvironment (destroys destructible walls on its way) or PassesEnvironment (flies through)
    destroy_walls: bool = False   # PiercesEnvironment: breaks destructible tiles it passes (Shelly/Colt super)
    bounce: bool = False          # bounces off walls (Rico)
    boomerang: bool = False
    falloff: tuple = (100.0, 100.0)   # damage percent at start / end of the flight
    pushback: float = 0.0         # tiles
    area: AreaSpec = None         # spawned at the end (explosion / puddle)


@dataclass
class SummonSpec:
    name: str
    hp: float                     # power 11
    radius: float
    speed: float                  # tiles/s (0 = building)
    range: float                  # tiles
    damage: float                 # power 11 per shot
    interval_s: float
    bullets: int = 1
    proj: ProjSpec = None
    heal: float = 0.0             # healing station: hp/s to allies nearby (est)
    lifetime_s: float = 0.0       # 0 = until destroyed


@dataclass
class AttackSpec:
    name: str
    behavior: str                 # 'attack' (projectiles), 'melee' (instant cone), 'charge' (dash), 'generic' (super by kind)
    range: float = 0.0
    reload_s: float = DEFAULT_RELOAD_S
    ammo: int = 3
    damage: float = 0.0           # power 11, per bullet / per hit
    damage_p1: float = 0.0        # power 1 (super charge is computed from this, DamageForUlti if set)
    bullets: int = 1
    spread_deg: float = 0.0       # total cone angle of one volley (raw Spread interpreted as degrees, est)
    volleys: int = 1
    volley_s: float = 0.1
    active_s: float = 0.15
    cooldown_s: float = 0.05
    proj: ProjSpec = None
    charge_speed: float = 0.0     # tiles/s
    charge_max_range: bool = False
    charge_type: str = None       # Normal (Bull: breaks walls on the way), Jump (El Primo: over walls), Bounce, ...
    area: AreaSpec = None         # area effect left by the skill (Bull's slow area, Trunk's ants)
    summon: SummonSpec = None
    kind: str = None              # ability profile kind (damage_aimed, dash_engage, heal_team, ...)
    aim: str = None               # profile aim (aimed / thrown / self / auto)
    cooldown_ticks: int = 0       # gadgets
    uses: int = 3                 # gadgets per match (est)


@dataclass
class BrawlerSpec:
    key: str
    name: str
    internal: str
    hp: float                     # power 11
    speed: float                  # tiles/s
    radius: float                 # tiles
    ulti_mul: float               # UltiChargeMul (percent)
    ulti_ulti_mul: float          # UltiChargeUltiMul (percent): charge from super hits
    weapon: AttackSpec
    super: AttackSpec
    gadget: AttackSpec
    role: str = None
    profile: dict = field(default_factory=dict)


def _area(name, damage=0.0):
    if not name:
        return None
    a = load('area_effects').get('area_effects', {}).get(name)
    if not a:
        return None
    r = float(a.get('Radius') or 0) / UNITS_PER_TILE
    st = (a.get('StatusEffectEnemy') or '')
    slow = .3 if 'slow' in st.lower() else 0.0
    dmg = float(a.get('Damage') or 0) * POWER11 or damage
    return AreaSpec(radius=r, time_s=float(a.get('TimeMs') or 0) / 1000.0, kind=a.get('Type') or 'Damage', damage=dmg, slow=slow,
                    pushback=float(a.get('PushbackStrength') or 0) / UNITS_PER_TILE, destroys=bool(a.get('DestroysEnvironment')))


def _proj(p):
    if not p:
        return None
    return ProjSpec(name=p.get('name'), speed=float(p.get('speed_tiles_s') or 10.0), radius=float(p.get('radius_tiles') or DEFAULT_PROJ_RADIUS),
                    lob=bool(p.get('lob')), pierce_chars=bool(p.get('pierces_characters')),
                    pierce_walls=bool(p.get('pierces_walls') or p.get('passes_walls')), destroy_walls=bool(p.get('pierces_walls')),
                    bounce=bool(p.get('bouncing')),
                    boomerang=bool(p.get('boomerang_type')),
                    falloff=(float(p.get('damage_percent_start') or 100), float(p.get('damage_percent_end') or 100)),
                    pushback=float(p.get('pushback_strength') or 0) / UNITS_PER_TILE, area=_area(p.get('spawn_area_effect')))


def _summon(name):
    r = raw('characters').get(name) if name else None
    if not r:
        return None
    pj = load('projectiles').get('projectiles', {}).get(r.get('AutoAttackProjectile'))
    spec = SummonSpec(name=name, hp=float(r.get('Hitpoints') or 2000) * POWER11, radius=float(r.get('CollisionRadius') or 120) / UNITS_PER_TILE,
                      speed=float(r.get('Speed') or 0) / UNITS_PER_TILE, range=float(r.get('AutoAttackRange') or 0) / 3.0,
                      damage=float(r.get('AutoAttackDamage') or 0) * POWER11, interval_s=float(r.get('AutoAttackSpeedMs') or 1000) / 1000.0,
                      bullets=int(r.get('AutoAttackBulletsPerShot') or 1), proj=_proj(pj))
    if 'Heal' in name:
        spec.heal = 0.06 * spec.hp           # est: healing station heals ~400 hp/s at power 11
        spec.range = max(spec.range, 3.0)
    return spec


def attack_spec(s, kind=None, aim=None):
    """skills.json record (or the weapon/super summary in characters.json) -> AttackSpec."""
    if not s:
        return AttackSpec(name='none', behavior='generic', kind=kind, aim=aim)
    beh = (s.get('behavior') or '').lower()
    projs = s.get('projectiles') or []
    rs = raw('skills').get(s.get('name')) or {}
    dfu = rs.get('DamageForUlti')
    dmg1 = float(s.get('damage') or 0)
    spec = AttackSpec(name=s.get('name'), behavior='attack', range=float(s.get('range_tiles') or 0),
                      reload_s=float(s.get('reload_s') or DEFAULT_RELOAD_S), ammo=int(s.get('ammo') or 3),
                      damage=dmg1 * POWER11, damage_p1=float(dfu) if dfu and dfu > 0 else dmg1,
                      bullets=max(1, int(s.get('bullets_per_attack') or 1)), spread_deg=float(s.get('spread') or 0),
                      volley_s=max(.05, float(s.get('ms_between_attacks') or 100) / 1000.0),
                      active_s=float(s.get('active_time_ms') or 150) / 1000.0, cooldown_s=float(s.get('cooldown_ms') or 50) / 1000.0,
                      proj=_proj(projs[0]) if projs else None, kind=kind, aim=aim)
    if s.get('active_time_ms') and s.get('ms_between_attacks'):
        # number of volleys per attack: ActiveTime / MsBetweenAttacks (Colt 650/100 = 6, Rico 600/120 = 5, Pam 950/100 = 9, Darryl 550/250 = 2)
        spec.volleys = max(1, int(s['active_time_ms'] // s['ms_between_attacks']))
    if s.get('area_effect'):
        spec.area = _area(s.get('area_effect'))
        if spec.area is None and s.get('area_effect_radius_units'):
            spec.area = AreaSpec(radius=float(s['area_effect_radius_units']) / UNITS_PER_TILE, time_s=float(s.get('area_effect_time_ms') or 1000) / 1000.0)
    if s.get('summoned_characters'):
        spec.summon = _summon(s['summoned_characters'])
    if beh == 'charge':
        spec.behavior = 'charge'
        spec.charge_speed = float(s.get('charge_speed_units_s') or 2000) / UNITS_PER_TILE
        spec.charge_max_range = bool(s.get('always_cast_at_max_range'))
        spec.charge_type = s.get('charge_type') or 'Normal'
    elif beh == 'attack' and not projs:
        spec.behavior = 'melee' if spec.range > 0 and dmg1 > 0 else 'generic'
    elif beh != 'attack':
        spec.behavior = 'generic'
    return spec


@lru_cache(maxsize=None)
def brawler(name):
    """BrawlerSpec for a brawler name (any spelling); KeyError for unknown names."""
    key = find_key(name)
    if key is None:
        raise KeyError(f'unknown brawler {name!r}')
    c = brawlers()[key]
    prof = profiles().get(key) or {}
    sk = load('skills').get('skills', {})
    w = sk.get((c.get('weapon') or {}).get('name')) or c.get('weapon')
    su = sk.get((c.get('super') or {}).get('name')) or c.get('super')
    psup = prof.get('super') or {}
    weapon = attack_spec(w, (prof.get('attack') or {}).get('kind'), (prof.get('attack') or {}).get('aim'))
    sup = attack_spec(su, psup.get('kind'), psup.get('aim'))
    if not sup.range:
        sup.range = float(psup.get('range') or weapon.range or 6.0)
    # gadget: first gadget of the brawler in gadgets.json (the bot uses the first profile gadget too)
    gl = load('gadgets').get('gadgets', {}).get(c.get('internal_name')) or []
    pg = (prof.get('gadgets') or [{}])[0]
    g0 = gl[0] if gl else {}
    gsk = g0.get('skill')
    if isinstance(gsk, str):
        gsk = sk.get(gsk)
    gadget = attack_spec(gsk, pg.get('kind'), pg.get('aim'))
    acc = g0.get('accessory') or {}
    gadget.cooldown_ticks = int(acc.get('Cooldown') or round(float(g0.get('cooldown_s') or 0) * 20) or DEFAULT_GADGET_COOLDOWN_TICKS)
    if acc.get('AreaEffect') and gadget.area is None:
        gadget.area = _area(acc.get('AreaEffect'))
    if gadget.behavior == 'attack' and not gadget.damage:
        gadget.damage, gadget.damage_p1 = weapon.damage, weapon.damage_p1
    return BrawlerSpec(key=key, name=c.get('name_en') or key, internal=c.get('internal_name'),
                       hp=float(c.get('hitpoints_power11') or 2 * float(c.get('hitpoints') or 3000)),
                       speed=float(c.get('speed_tiles_s') or 2.5), radius=float(c.get('collision_radius_tiles') or .4),
                       ulti_mul=float(c.get('ulti_charge_mul') or 100), ulti_ulti_mul=float(c.get('ulti_charge_ulti_mul') or 100),
                       weapon=weapon, super=sup, gadget=gadget, role=prof.get('role'), profile=prof)


# ---- Brawl Ball ------------------------------------------------------------------------------------------------------------
def brawl_ball():
    return load('brawl_ball')


def find_map(name):
    """Map id ('Laserball_3') or EN/DE name ('Volltrefferpark', 'Pinhole Punt') -> (map_id, record)."""
    maps = brawl_ball()['maps']
    if name in maps:
        return name, maps[name]
    low = str(name).strip().lower()
    for mid, m in maps.items():
        names = [n.lower() for n in (m.get('names_en') or []) + (m.get('names_de') or [])]
        if low in names or mid.lower() == low:
            return mid, m
    for mid, m in maps.items():                       # loose match (umlauts typed as ae/oe/ue, partial names)
        names = [n.lower().replace('ä', 'ae').replace('ö', 'oe').replace('ü', 'ue') for n in (m.get('names_en') or []) + (m.get('names_de') or [])]
        if any(low.replace('ä', 'ae').replace('ö', 'oe').replace('ü', 'ue') in n for n in names):
            return mid, m
    raise KeyError(f'unknown Brawl Ball map {name!r}')


def tile_table():
    """tile code -> flags dict (tiles.json)."""
    out = {}
    for t in load('tiles').get('tiles', []):
        code = t.get('code')
        if code and code not in ('-', '.') and code not in out:
            out[code] = t
    out['.'] = dict(name='Open', blocks_movement=False, blocks_projectiles=False, destructible=False, is_bush=False)
    return out


def map_display_name(rec, mid):
    return ((rec.get('names_de') or []) + (rec.get('names_en') or []) + [mid])[0]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
