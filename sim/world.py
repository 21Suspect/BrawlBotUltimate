"""Deterministic 2D Brawl Ball world at 20 ticks/s in tile coordinates (x right 0..21, y down 0..33, grid row 0 = top).

    w = World('Volltrefferpark', (['colt', 'bull', 'poco'], ['shelly', 'piper', 'trunk']), seed=1)
    events = w.step({pid: dict(move=(dx, dy), shoot=(dx, dy) | 'auto' | None, super=..., gadget=...)})

Team 0 starts at the bottom (grid spawns '1', respawns '6') and attacks the top goal; team 1 the other way round.
All actions are WORLD vectors (observe.py rotates them for team 1). Brawl Ball rules: sim/rules.py. Approximations: sim/README.md."""
import math
import random

from . import data
from . import rules as R

DT = R.DT


# ---- map -------------------------------------------------------------------------------------------------------------------
class MapGrid:
    """Tile flags of one Brawl Ball map. Outside the grid counts as wall."""

    def __init__(self, name):
        self.id, self.rec = data.find_map(name)
        self.name = data.map_display_name(self.rec, self.id)
        self.grid = [list(r) for r in self.rec['grid']]
        self.h, self.w = len(self.grid), len(self.grid[0])
        self.table = data.tile_table()
        self.goals = self.rec.get('goals') or {}
        obj = self.rec.get('objects') or {}
        c = lambda pts: [(x + .5, y + .5) for x, y in pts]
        self.spawns = {0: c(obj.get('1', [])), 1: c(obj.get('2', []))}
        self.respawns = {0: c(obj.get('6', [])) or c(obj.get('1', [])), 1: c(obj.get('7', [])) or c(obj.get('2', []))}
        self.ball_spawn = c(obj['8'])[0] if obj.get('8') else (self.w / 2.0, self.h / 2.0)
        self.point_symmetric = bool(self.rec.get('point_symmetric_180'))
        self.reset()

    def reset(self):
        self.codes = [row[:] for row in self.grid]
        self.move_block = [bytearray(self.w) for _ in range(self.h)]
        self.proj_block = [bytearray(self.w) for _ in range(self.h)]
        self.bush = [bytearray(self.w) for _ in range(self.h)]
        self.destructible = [bytearray(self.w) for _ in range(self.h)]
        self.visible = [bytearray(self.w) for _ in range(self.h)]     # blocking tile that is drawn in the game (J/V are invisible)
        for j in range(self.h):
            for i in range(self.w):
                self._set(i, j, self.codes[j][i])
        self.version = 0

    def _set(self, i, j, code):
        t = self.table.get(code) or {}
        self.move_block[j][i] = 1 if t.get('blocks_movement') else 0
        self.proj_block[j][i] = 1 if t.get('blocks_projectiles') else 0
        self.bush[j][i] = 1 if t.get('is_bush') else 0
        self.destructible[j][i] = 1 if t.get('destructible') and not t.get('is_bush') else 0
        self.visible[j][i] = 1 if t.get('blocks_movement') and t.get('map_editor_visible', True) else 0

    def blocks_move(self, i, j):
        return i < 0 or j < 0 or i >= self.w or j >= self.h or self.move_block[j][i]

    def blocks_proj(self, i, j):
        return i < 0 or j < 0 or i >= self.w or j >= self.h or self.proj_block[j][i]

    def in_bush(self, x, y):
        i, j = int(x), int(y)
        return 0 <= i < self.w and 0 <= j < self.h and self.bush[j][i] == 1

    def destroy(self, i, j):
        """Break a destructible wall/bush tile (supers flagged DestroysEnvironment). Returns True if something changed."""
        if 0 <= i < self.w and 0 <= j < self.h and (self.destructible[j][i] or self.bush[j][i]):
            self.codes[j][i] = '.'
            self._set(i, j, '.')
            self.version += 1
            return True
        return False

    def line_free(self, x0, y0, x1, y1, step=.25):
        """No projectile-blocking tile on the straight segment (centre line)."""
        d = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(d / step))
        for k in range(1, n + 1):
            f = k / n
            if self.blocks_proj(int(math.floor(x0 + (x1 - x0) * f)), int(math.floor(y0 + (y1 - y0) * f))):
                return False
        return True


def circle_hits(m, x, y, r, proj=False):
    """Does a circle overlap a blocking tile (movement or projectile flags)?"""
    blk = m.blocks_proj if proj else m.blocks_move
    for j in range(int(math.floor(y - r)), int(math.floor(y + r)) + 1):
        for i in range(int(math.floor(x - r)), int(math.floor(x + r)) + 1):
            if blk(i, j):
                cx = x if i <= x <= i + 1 else (i if x < i else i + 1)
                cy = y if j <= y <= j + 1 else (j if y < j else j + 1)
                if (x - cx) ** 2 + (y - cy) ** 2 < r * r - 1e-9:
                    return True
    return False


def resolve(m, x, y, r):
    """Push a circle out of blocking tiles (closest-point normals -> sliding along walls)."""
    for _ in range(4):
        moved = False
        for j in range(int(math.floor(y - r)), int(math.floor(y + r)) + 1):
            for i in range(int(math.floor(x - r)), int(math.floor(x + r)) + 1):
                if not m.blocks_move(i, j):
                    continue
                cx = x if i <= x <= i + 1 else (i if x < i else i + 1)
                cy = y if j <= y <= j + 1 else (j if y < j else j + 1)
                dx, dy = x - cx, y - cy
                d2 = dx * dx + dy * dy
                if d2 >= r * r:
                    continue
                if d2 > 1e-12:
                    d = math.sqrt(d2)
                    k = (r - d) / d
                    x, y = x + dx * k, y + dy * k
                else:                                        # centre inside the tile: leave on the shortest axis
                    opts = ((x - i, -1, 0), (i + 1 - x, 1, 0), (y - j, 0, -1), (j + 1 - y, 0, 1))
                    pen, sx, sy = min(opts)
                    x, y = x + sx * (pen + r), y + sy * (pen + r)
                moved = True
        if not moved:
            break
    return x, y


def move_circle(m, x, y, r, dx, dy):
    """Move a circle by (dx, dy) with wall sliding; substeps keep fast dashes from tunnelling."""
    n = max(1, int(math.ceil(max(abs(dx), abs(dy)) / .25)))
    sx, sy = dx / n, dy / n
    for _ in range(n):
        x, y = resolve(m, x + sx, y + sy, r)
    return x, y


def _dmg_k(src):
    return src.owner.dmg_k if isinstance(src, Summon) else src.dmg_k


def _unit(v):
    n = math.hypot(v[0], v[1])
    return (v[0] / n, v[1] / n) if n > 1e-9 else None


def _rot(v, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return v[0] * c - v[1] * s, v[0] * s + v[1] * c


# ---- entities ----------------------------------------------------------------------------------------------------------------
class Unit:
    """Common part of brawlers and summons (targets of projectiles)."""
    is_summon = False

    def dist2(self, x, y):
        return (self.x - x) ** 2 + (self.y - y) ** 2


class Player(Unit):
    def __init__(self, pid, team, slot, spec, power=11):
        self.pid, self.team, self.slot, self.spec = pid, team, slot, spec
        self.uid = pid
        k = (1 + .1 * (power - 1)) / 2.0                   # specs are power 11 (= 2x power 1)
        self.max_hp = spec.hp * k
        self.dmg_k = k
        self.radius = spec.radius
        self.stats = dict(goals=0, assists=0, takedowns=0, deaths=0, damage=0.0, damage_taken=0.0, heal=0.0, ball_ticks=0,
                          shots=0, hits=0, kicks=0, passes=0, supers=0, gadgets=0, pickups=0)
        self.x = self.y = 0.0
        self.reset_state(0.0)

    def reset_state(self, t):
        self.alive = True
        self.hp = self.max_hp
        self.respawn_t = None
        self.ammo = float(self.spec.weapon.ammo)
        self.super_charge = getattr(self, 'super_charge', 0.0)
        self.gadget_uses = getattr(self, 'gadget_uses', R.GADGET_USES)
        self.gadget_ready_t = getattr(self, 'gadget_ready_t', 0.0)
        self.facing = (0.0, -1.0) if self.team == 0 else (0.0, 1.0)
        self.move_dir = None
        self.volleys = []                                   # pending volleys: [tick, skill, aim(unit), dist, kind]
        self.busy_until = t
        self.dash = None
        self.slow_until = self.stun_until = self.shield_until = self.boost_until = -1.0
        self.spawn_prot_until = -1.0
        self.last_combat_t = -1e9
        self.revealed_until = -1.0
        self.vx = self.vy = 0.0

    @property
    def speed(self):
        return self.spec.speed

    def label(self):
        return f'{self.spec.key}#{self.pid}'


class Summon(Unit):
    is_summon = True

    def __init__(self, uid, owner, spec, x, y, t):
        self.uid, self.owner, self.team, self.spec = uid, owner, owner.team, spec
        self.x, self.y = x, y
        self.max_hp = self.hp = spec.hp * owner.dmg_k
        self.radius = spec.radius
        self.alive = True
        self.next_shot = t + .5
        self.born = t
        self.vx = self.vy = 0.0
        self.revealed_until = -1.0
        self.spawn_prot_until = -1.0
        self.shield_until = -1.0
        self.slow_until = self.stun_until = -1.0
        self.last_combat_t = t


class Projectile:
    __slots__ = ('owner', 'team', 'x', 'y', 'dx', 'dy', 'speed', 'left', 'total', 'radius', 'damage', 'dmg_p1', 'spec', 'kind',
                 'hit', 'lob_t', 'lob_T', 'tx', 'ty', 'sx', 'sy', 'back', 'alive', 'summon')

    def __init__(self, **kw):
        self.hit = set()
        self.lob_t = self.lob_T = None
        self.back = False
        self.alive = True
        self.summon = None
        for k, v in kw.items():
            setattr(self, k, v)


class Area:
    __slots__ = ('owner', 'team', 'x', 'y', 'radius', 'until', 'damage', 'slow', 'heal', 'next_t', 'kind')

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class Ball:
    def __init__(self, x, y):
        self.radius = R.BALL_RADIUS
        self.place(x, y)

    def place(self, x, y):
        self.x, self.y = x, y
        self.vx = self.vy = 0.0
        self.owner = None                                   # Player or None
        self.travel_left = 0.0
        self.kicker = None
        self.repick_until = -1.0
        self.last_owner = None
        self.prev_owner = None                              # for assists
        self.super_kick = False

    @property
    def moving(self):
        return self.owner is None and (abs(self.vx) > 1e-6 or abs(self.vy) > 1e-6)


# ---- world -------------------------------------------------------------------------------------------------------------------
class World:
    def __init__(self, map_name='Volltrefferpark', teams=(('colt', 'bull', 'poco'), ('colt', 'bull', 'poco')), seed=0, power=11,
                 reveal_dist=None):
        self.map = map_name if isinstance(map_name, MapGrid) else MapGrid(map_name)
        self.team_keys = [list(teams[0]), list(teams[1])]
        self.power = power
        self.reveal_dist = R.REVEAL_DIST if reveal_dist is None else reveal_dist
        self.reset(seed)

    # -- setup --
    def reset(self, seed=0):
        self.seed = seed
        self.rng = random.Random(seed)
        self.map.reset()
        self.players = []
        for team in (0, 1):
            for slot, key in enumerate(self.team_keys[team]):
                spec = data.brawler(key)
                self.players.append(Player(len(self.players), team, slot, spec, self.power))
        self.tick = 0
        self.t = 0.0                                        # match clock (s); stops during the goal pause
        self.wall_t = 0.0                                   # simulated time including pauses
        self.score = [0, 0]
        self.done, self.winner = False, None
        self.projectiles, self.areas, self.summons = [], [], []
        self.ball = Ball(*self.map.ball_spawn)
        self.pause_until = -1.0
        self.goals = []                                     # (t, team, pid)
        self._uid = 100
        self._vis_tick = -1
        self.events = []
        self.kickoff()
        return self

    def kickoff(self):
        for p in self.players:
            sp = self.map.spawns[p.team]
            p.x, p.y = sp[p.slot % len(sp)] if sp else (self.map.w / 2, self.map.h / 2)
            p.reset_state(self.t)
        self.ball.place(*self.map.ball_spawn)
        self.projectiles, self.areas, self.summons = [], [], []

    def player(self, pid):
        return self.players[pid]

    def team_players(self, team):
        return [p for p in self.players if p.team == team]

    def units(self):
        return [p for p in self.players if p.alive] + [s for s in self.summons if s.alive]

    @property
    def in_pause(self):
        return self.wall_t < self.pause_until

    # -- visibility --
    def visible_to(self, team, u):
        """Can team see unit u (bushes: hidden unless revealed by attacking/being hit, carrying the ball or an enemy within reveal_dist)."""
        if u.team == team:
            return True
        if not u.alive:
            return False
        if not self.map.in_bush(u.x, u.y):
            return True
        if u.revealed_until > self.wall_t or (not u.is_summon and self.ball.owner is u):
            return True
        r2 = self.reveal_dist ** 2
        return any(p.alive and p.team == team and u.dist2(p.x, p.y) <= r2 for p in self.players)

    # -- step --
    def step(self, actions=None):
        """Advance one tick. actions: {pid: dict(move, shoot, super, gadget)} in world vectors. Returns the events of this tick."""
        self.events = ev = []
        if self.done:
            return ev
        actions = actions or {}
        self.tick += 1
        self.wall_t += DT
        if self.pause_until > 0:
            if self.wall_t < self.pause_until - 1e-9:
                return ev
            self.pause_until = -1.0
            self.kickoff()
        self.t += DT
        t = self.wall_t
        for p in self.players:
            if not p.alive:
                if p.respawn_t is not None and t >= p.respawn_t:
                    self._respawn(p)
                continue
        for p in self.players:
            if p.alive:
                self._act(p, actions.get(p.pid) or {}, t)
        for p in self.players:
            if p.alive:
                self._volleys(p, t)
        self._projectiles(t)
        self._areas(t)
        self._summons(t)
        self._ball(t)
        for p in self.players:
            if p.alive:
                self._passive(p, t)
        done, win = R.match_result(self.score, self.t)
        if done:
            self.done, self.winner = True, win
            ev.append(dict(type='end', winner=win, score=tuple(self.score)))
        return ev

    # -- players --
    def _respawn(self, p):
        rs = self.map.respawns[p.team]
        p.x, p.y = rs[p.slot % len(rs)]
        p.reset_state(self.wall_t)
        p.spawn_prot_until = self.wall_t + R.SPAWN_PROTECTION_S
        self.events.append(dict(type='respawn', pid=p.pid))

    def _speed(self, u, t):
        s = u.spec.speed
        if u.slow_until > t:
            s *= 1 - R.SLOW_FACTOR
        if getattr(u, 'boost_until', -1) > t:
            s *= 1.2
        return s

    def _act(self, p, a, t):
        mv = a.get('move')
        p.move_dir = _unit(mv) if mv is not None else None
        if p.move_dir:
            p.facing = p.move_dir
        stunned = p.stun_until > t
        ox, oy = p.x, p.y
        if p.dash is not None:
            self._dash_step(p, t)
        elif p.move_dir and not stunned:
            sp = self._speed(p, t) * DT
            p.x, p.y = move_circle(self.map, p.x, p.y, p.radius, p.move_dir[0] * sp, p.move_dir[1] * sp)
        p.vx, p.vy = (p.x - ox) / DT, (p.y - oy) / DT
        if stunned or p.dash is not None:
            return
        carrying = self.ball.owner is p
        if a.get('super') is not None and p.super_charge >= 1.0 and t >= p.busy_until:
            if carrying:
                self._kick(p, a['super'], t, super_kick=True)
            else:
                self._use_super(p, a['super'], t)
            return
        if a.get('gadget') is not None and p.gadget_uses > 0 and t >= p.gadget_ready_t and t >= p.busy_until:
            self._use_gadget(p, a['gadget'], t)
        if a.get('shoot') is not None and t >= p.busy_until:
            if carrying:
                self._kick(p, a['shoot'], t)
            elif p.ammo >= 1.0:
                self._attack(p, p.spec.weapon, a['shoot'], t, 'weapon')
                p.ammo -= 1.0

    def _aim(self, p, aim, rng, t):
        """aim (world vector or 'auto') -> (unit direction, distance). Auto = nearest visible enemy in range, else facing."""
        if isinstance(aim, str) or aim is None:
            best = None
            for u in self.units():
                if u.team == p.team or not self.visible_to(p.team, u):
                    continue
                d = math.sqrt(u.dist2(p.x, p.y))
                if d <= rng + u.radius and (best is None or d < best[0]):
                    best = (d, u)
            if best:
                d, u = best
                return _unit((u.x - p.x, u.y - p.y)) or p.facing, d
            return p.facing, rng
        u = _unit(aim)
        if u is None:
            return p.facing, rng
        return u, min(rng, math.hypot(aim[0], aim[1]))

    def _attack(self, p, sk, aim, t, kind):
        """Start an attack (weapon / super / gadget skill): schedules its volleys."""
        rng = sk.range or 5.0
        u, d = self._aim(p, aim, rng, t)
        p.facing = u
        p.spawn_prot_until = -1.0
        p.last_combat_t = t
        if self.map.in_bush(p.x, p.y):
            p.revealed_until = t + R.REVEAL_ATTACK_S
        n = max(1, sk.volleys)
        for k in range(n):
            p.volleys.append([self.tick + int(round(k * sk.volley_s / DT)), sk, u, d, kind])
        p.busy_until = t + max(sk.active_s, (n - 1) * sk.volley_s + DT) + sk.cooldown_s
        if kind == 'weapon':
            p.stats['shots'] += 1
        self._volleys(p, t)

    def _volleys(self, p, t):
        if not p.volleys:
            return
        keep = []
        for v in p.volleys:
            if v[0] <= self.tick:
                self._fire(p, v[1], v[2], v[3], v[4], t)
            else:
                keep.append(v)
        p.volleys = keep

    def _fire(self, p, sk, u, d, kind, t):
        dmg = sk.damage * p.dmg_k
        dmg1 = sk.damage_p1
        if dmg <= 0 and kind != 'weapon':
            dmg, dmg1 = p.spec.weapon.damage * p.dmg_k * 1.5, p.spec.weapon.damage_p1 * 1.5   # est: supers without damage data
        if sk.behavior == 'melee' or sk.proj is None:
            self._melee(p, sk, u, dmg, dmg1, kind, t)
            return
        pj = sk.proj
        n = max(1, sk.bullets)
        for b in range(n):
            ang = 0.0 if n == 1 else -sk.spread_deg / 2 + sk.spread_deg * b / (n - 1)
            dx, dy = _rot(u, ang) if ang else u
            pr = Projectile(owner=p, team=p.team, x=p.x, y=p.y, dx=dx, dy=dy, speed=pj.speed, left=sk.range, total=sk.range,
                            radius=pj.radius, damage=dmg, dmg_p1=dmg1, spec=pj, kind=kind)
            if pj.lob:
                dist = max(1.0, min(sk.range, d))
                pr.tx, pr.ty = p.x + dx * dist, p.y + dy * dist
                pr.sx, pr.sy = p.x, p.y
                pr.lob_t, pr.lob_T = 0.0, min(data.LOB_MAX_T, max(data.LOB_MIN_T, dist / max(pj.speed, .1)))
            if sk.summon is not None and kind == 'super':
                pr.summon = sk.summon
                if not pj.lob:
                    pr.left = pr.total = max(1.0, min(sk.range, d))
            self.projectiles.append(pr)

    def _melee(self, p, sk, u, dmg, dmg1, kind, t):
        rng = sk.range or 2.0
        half = math.radians(data.MELEE_CONE_DEG / 2)
        for e in self.units():
            if e.team == p.team:
                continue
            dx, dy = e.x - p.x, e.y - p.y
            d = math.hypot(dx, dy)
            if d > rng + e.radius:
                continue
            if d > .5 and math.acos(max(-1.0, min(1.0, (dx * u[0] + dy * u[1]) / d))) > half:
                continue
            self.damage(e, dmg, p, kind, dmg1)

    def _dash_step(self, p, t):
        ds = p.dash
        step = min(ds['speed'] * DT, ds['left'])
        ctype = ds.get('type')
        if ctype == 'Normal' and ds['kind'] == 'super':          # Bull-like charge: breaks destructible walls in front
            self._destroy_radius(p.x + ds['u'][0] * (p.radius + .3), p.y + ds['u'][1] * (p.radius + .3), .45)
        if ctype == 'Jump':                                       # El Primo-like jump: over walls, lands on free ground
            nx, ny = p.x + ds['u'][0] * step, p.y + ds['u'][1] * step
            nx, ny = min(max(nx, p.radius), self.map.w - p.radius), min(max(ny, p.radius), self.map.h - p.radius)
            if ds['left'] - step <= 1e-6:
                if ds['kind'] == 'super':
                    self._destroy_radius(nx, ny, 1.0)
                nx, ny = resolve(self.map, nx, ny, p.radius)
        else:
            nx, ny = move_circle(self.map, p.x, p.y, p.radius, ds['u'][0] * step, ds['u'][1] * step)
        moved = math.hypot(nx - p.x, ny - p.y)
        p.x, p.y = nx, ny
        ds['left'] -= step
        if ds['damage'] > 0:
            for e in self.units():
                if e.team != p.team and e.uid not in ds['hit'] and math.sqrt(e.dist2(p.x, p.y)) <= R.DASH_HIT_RADIUS + e.radius:
                    ds['hit'].add(e.uid)
                    self.damage(e, ds['damage'], p, ds['kind'], ds['dmg1'])
                    if ds.get('push'):
                        self._push(e, ds['u'], ds['push'])
        if ds['left'] <= 1e-6 or moved < step * .3:      # arrived or blocked by a wall
            sk = ds['skill']
            if sk is not None and sk.area is not None:
                self._spawn_area(p, sk, p.x, p.y, ds['kind'])
            p.dash = None

    def _start_dash(self, p, sk, aim, t, kind, damage=None):
        rng = sk.range or 4.0
        u, d = self._aim(p, aim, rng, t)
        if sk.charge_max_range or isinstance(aim, str) or aim is None:
            d = rng
        dmg = (sk.damage * p.dmg_k) if damage is None else damage
        push = (data.raw('skills').get(sk.name) or {}).get('ChargePushback')
        p.dash = dict(u=u, left=max(.5, d), speed=max(sk.charge_speed, 6.0), damage=dmg, dmg1=sk.damage_p1, hit=set(), kind=kind,
                      skill=sk, push=float(push) / 300.0 if push else 0.0, type=sk.charge_type)
        p.facing = u
        p.spawn_prot_until = -1.0
        p.last_combat_t = t
        p.busy_until = t + d / max(sk.charge_speed, 6.0) + sk.cooldown_s

    # -- abilities --
    def _use_super(self, p, aim, t):
        sk = p.spec.super
        p.super_charge = 0.0
        p.stats['supers'] += 1
        self.events.append(dict(type='super', pid=p.pid))
        self._ability(p, sk, aim, t, 'super', strength=1.0)

    def _use_gadget(self, p, aim, t):
        sk = p.spec.gadget
        p.gadget_uses -= 1
        p.gadget_ready_t = t + sk.cooldown_ticks * DT
        p.stats['gadgets'] += 1
        p.spawn_prot_until = -1.0
        self.events.append(dict(type='gadget', pid=p.pid))
        self._ability(p, sk, aim, t, 'gadget', strength=.5)

    def _ability(self, p, sk, aim, t, kind, strength):
        """Super/gadget: data-driven when the skill is an attack/charge, else a generic effect by profile kind."""
        k = sk.kind or 'other'
        if sk.behavior == 'charge':
            self._start_dash(p, sk, aim, t, kind)
            return
        if sk.behavior in ('attack', 'melee') and (sk.proj is not None or sk.behavior == 'melee'):
            self._attack(p, sk, aim, t, kind)
            if k in ('heal_team', 'heal_self'):
                self._heal_around(p, 4.0 if k == 'heal_team' else 0.0, R.HEAL_FRAC * strength)
            return
        rng = sk.range or 6.0
        u, d = self._aim(p, aim, rng, t)
        wdmg = p.spec.weapon.damage * p.dmg_k
        p.last_combat_t = t
        if k in ('heal_team', 'heal_self'):
            self._heal_around(p, 4.0 if k == 'heal_team' else 0.0, R.HEAL_FRAC * strength)
        elif k == 'shield':
            p.shield_until = t + R.SHIELD_S * (1 if strength >= 1 else .6)
        elif k == 'buff':
            p.boost_until = t + 3.0
            p.ammo = min(float(p.spec.weapon.ammo), p.ammo + 1.0)
        elif k in ('dash_engage', 'dash_escape', 'teleport'):
            fake = data.AttackSpec(name=sk.name, behavior='charge', range=rng if strength >= 1 else min(rng, 4.0), charge_speed=12.0,
                                   damage=wdmg * strength if k == 'dash_engage' else 0.0, damage_p1=0.0)
            self._start_dash(p, fake, aim, t, kind)
        elif k in ('knockback', 'pull'):
            for e in self.units():
                if e.team != p.team and math.sqrt(e.dist2(p.x, p.y)) <= 3.0 + e.radius:
                    v = _unit((e.x - p.x, e.y - p.y)) or u
                    self.damage(e, wdmg * .5 * strength, p, kind, 0.0)
                    self._push(e, v if k == 'knockback' else (-v[0], -v[1]), R.KNOCKBACK_TILES * strength)
                    e.stun_until = t + R.STUN_S
        elif k in ('debuff', 'area_control', 'damage_thrown', 'damage_aimed'):
            cx, cy = p.x + u[0] * d, p.y + u[1] * d
            if k == 'debuff' and (sk.aim in ('self', 'auto') or aim is None):
                cx, cy = p.x, p.y
            area = sk.area or data.AreaSpec(radius=2.0, time_s=3.0 if k == 'area_control' else .1, kind='Dot' if k == 'area_control' else 'Damage')
            dmg = wdmg * (2.0 if k in ('damage_thrown', 'damage_aimed') else .5) * strength
            self.areas.append(Area(owner=p, team=p.team, x=cx, y=cy, radius=area.radius, until=t + max(area.time_s, DT), damage=dmg,
                                   slow=R.SLOW_FACTOR if k in ('debuff', 'area_control') else area.slow, heal=0.0, next_t=t,
                                   kind='dot' if area.time_s > .5 else 'once'))
        elif k == 'spawn':
            sp = sk.summon or data.SummonSpec(name='Turret', hp=4000, radius=.4, speed=0.0, range=7.0, damage=wdmg * .4, interval_s=.6)
            cx, cy = p.x + u[0] * min(d, 3.0), p.y + u[1] * min(d, 3.0)
            self._spawn_summon(p, sp, cx, cy, t)
        # mode_switch / other: no effect (documented)

    def _heal_around(self, p, radius, frac):
        for q in self.players:
            if q.alive and q.team == p.team and (q is p or math.sqrt(q.dist2(p.x, p.y)) <= radius):
                amt = min(q.max_hp - q.hp, frac * q.max_hp)
                q.hp += amt
                p.stats['heal'] += amt

    def _spawn_area(self, p, sk, x, y, kind):
        a = sk.area
        if a is None:
            return
        dmg = a.damage * p.dmg_k if a.damage else 0.0
        self.areas.append(Area(owner=p, team=p.team, x=x, y=y, radius=a.radius, until=self.wall_t + max(a.time_s, DT), damage=dmg,
                               slow=a.slow, heal=0.0, next_t=self.wall_t, kind='dot' if a.kind == 'Dot' else 'once'))

    def _spawn_summon(self, p, spec, x, y, t):
        x, y = resolve(self.map, x, y, spec.radius)
        self._uid += 1
        s = Summon(self._uid, p, spec, x, y, t)
        self.summons.append(s)
        own = [q for q in self.summons if q.alive and q.owner is p and q.spec.name == spec.name]
        if len(own) > 1:                                   # one summon of a kind per owner (Jessie/Penny turrets)
            own[0].alive = False

    def _destroy_radius(self, x, y, r):
        m = self.map
        for j in range(int(math.floor(y - r)), int(math.floor(y + r)) + 1):
            for i in range(int(math.floor(x - r)), int(math.floor(x + r)) + 1):
                if (i + .5 - x) ** 2 + (j + .5 - y) ** 2 <= (r + .3) ** 2 and 0 <= i < m.w and 0 <= j < m.h and m.destructible[j][i]:
                    m.destroy(i, j)

    def _push(self, e, u, dist):
        if dist <= 0 or not e.alive:
            return
        e.x, e.y = move_circle(self.map, e.x, e.y, e.radius, u[0] * dist, u[1] * dist)

    # -- damage --
    def damage(self, e, amount, src, kind='weapon', dmg_p1=0.0):
        """Apply damage to unit e from src (Player or Summon). Handles spawn protection, shields, super charge, death and ball drop."""
        t = self.wall_t
        if not e.alive or amount <= 0 or e.spawn_prot_until > t:
            return 0.0
        if e.shield_until > t:
            amount *= 1 - R.SHIELD_FRAC
        amount = min(amount, e.hp)
        e.hp -= amount
        e.last_combat_t = t
        if self.map.in_bush(e.x, e.y):
            e.revealed_until = max(e.revealed_until, t + R.REVEAL_HIT_S)
        attacker = src.owner if isinstance(src, Summon) else src
        if isinstance(attacker, Player):
            attacker.stats['damage'] += amount
            if kind == 'weapon':
                attacker.stats['hits'] += 1
            if kind in ('weapon', 'super') and isinstance(src, Player) and dmg_p1 > 0:
                # super charge = power-1 damage of the hit (DamageForUlti, falloff applied) * UltiChargeMul / 100 / SUPER_CHARGE_POINTS
                mul = src.spec.ulti_mul if kind == 'weapon' else src.spec.ulti_ulti_mul
                src.super_charge = min(1.0, src.super_charge + dmg_p1 * mul / 100.0 / R.SUPER_CHARGE_POINTS)
        if isinstance(e, Player):
            e.stats['damage_taken'] += amount
        self.events.append(dict(type='damage', src=getattr(attacker, 'pid', None), dst=getattr(e, 'pid', None), amount=amount,
                                dst_summon=e.is_summon))
        if e.hp <= 1e-6:
            self._kill(e, attacker)
        return amount

    def _kill(self, e, attacker):
        e.alive = False
        e.hp = 0.0
        if isinstance(e, Summon):
            return
        e.respawn_t = self.wall_t + R.RESPAWN_S
        e.volleys, e.dash = [], None
        e.stats['deaths'] += 1
        if isinstance(attacker, Player) and attacker.team != e.team:
            attacker.stats['takedowns'] += 1
        self.events.append(dict(type='death', pid=e.pid, by=getattr(attacker, 'pid', None)))
        if self.ball.owner is e:                            # carrier dies: ball drops where he stood
            self.ball.owner = None
            self.ball.x, self.ball.y = e.x, e.y
            self.ball.vx = self.ball.vy = 0.0
            self.ball.travel_left = 0.0

    # -- projectiles --
    def _projectiles(self, t):
        m = self.map
        alive = []
        units = self.units()
        for pr in self.projectiles:
            if pr.lob_T is not None:
                pr.lob_t += DT
                f = min(1.0, pr.lob_t / pr.lob_T)
                pr.x, pr.y = pr.sx + (pr.tx - pr.sx) * f, pr.sy + (pr.ty - pr.sy) * f
                if f >= 1.0:
                    self._land(pr, units)
                    continue
                alive.append(pr)
                continue
            step = pr.speed * DT
            n = max(1, int(math.ceil(step / .25)))
            h = step / n
            for _ in range(n):
                if pr.left <= 0:
                    break
                d = min(h, pr.left)
                ox, oy = pr.x, pr.y
                pr.x += pr.dx * d
                pr.y += pr.dy * d
                pr.left -= d
                ti, tj = int(math.floor(pr.x)), int(math.floor(pr.y))
                if pr.spec.destroy_walls and pr.kind == 'super' and m.proj_block[tj][ti] if 0 <= ti < m.w and 0 <= tj < m.h else False:
                    m.destroy(ti, tj)                       # PiercesEnvironment supers break cover on their way
                if not pr.spec.pierce_walls and m.blocks_proj(ti, tj):
                    if pr.spec.bounce:
                        i0, j0 = int(math.floor(ox)), int(math.floor(oy))
                        i1, j1 = int(math.floor(pr.x)), int(math.floor(pr.y))
                        if i1 != i0 and m.blocks_proj(i1, j0):
                            pr.dx = -pr.dx
                        if j1 != j0 and m.blocks_proj(i0, j1):
                            pr.dy = -pr.dy
                        if not ((i1 != i0 and m.blocks_proj(i1, j0)) or (j1 != j0 and m.blocks_proj(i0, j1))):
                            pr.dx, pr.dy = -pr.dx, -pr.dy
                        pr.x, pr.y = ox, oy
                        continue
                    pr.x, pr.y = ox, oy
                    self._end(pr, units, wall=True)
                    break
                if self._hits(pr, units):
                    break
            if not pr.alive:
                continue
            if pr.left <= 1e-9:
                if pr.spec.boomerang and not pr.back:
                    pr.back, pr.dx, pr.dy, pr.left = True, -pr.dx, -pr.dy, pr.total
                    pr.hit = set()
                    alive.append(pr)
                    continue
                self._end(pr, units)
                continue
            alive.append(pr)
        self.projectiles = [p for p in alive if p.alive]

    def _hits(self, pr, units):
        for u in units:
            if u.team == pr.team or not u.alive or u.uid in pr.hit:
                continue
            rr = pr.radius + u.radius
            if (u.x - pr.x) ** 2 + (u.y - pr.y) ** 2 <= rr * rr:
                pr.hit.add(u.uid)
                trav = 1.0 - pr.left / max(pr.total, 1e-9)
                f0, f1 = pr.spec.falloff
                k = (f0 + (f1 - f0) * trav) / 100.0
                self.damage(u, pr.damage * k, pr.owner, pr.kind, pr.dmg_p1 * k)
                if pr.spec.pushback and u.alive:
                    self._push(u, (pr.dx, pr.dy), pr.spec.pushback)
                if not pr.spec.pierce_chars:
                    self._end(pr, units, hit=u)
                    return True
        return False

    def _end(self, pr, units, wall=False, hit=None):
        pr.alive = False
        if pr.summon is not None:
            x, y = (pr.x - pr.dx * .5, pr.y - pr.dy * .5) if wall else (pr.x, pr.y)
            self._spawn_summon(pr.owner, pr.summon, x, y, self.wall_t)
        a = pr.spec.area
        if a is not None and a.radius > 0:
            self._explode(pr, a, pr.x, pr.y, units, skip=hit)

    def _land(self, pr, units):
        pr.alive = False
        if pr.summon is not None:
            self._spawn_summon(pr.owner, pr.summon, pr.x, pr.y, self.wall_t)
            return
        a = pr.spec.area
        if a is not None and a.radius > 0:
            self._explode(pr, a, pr.x, pr.y, units)
        else:                                               # lob without area: hits what stands at the landing spot
            for u in units:
                if u.team != pr.team and u.alive and math.sqrt(u.dist2(pr.x, pr.y)) <= max(pr.radius, .6) + u.radius:
                    self.damage(u, pr.damage, pr.owner, pr.kind, pr.dmg_p1)

    def _explode(self, pr, a, x, y, units, skip=None):
        if a.kind == 'Dot' or a.time_s > 1.2:              # puddle (Barley): damage over time, total ~ damage per second
            self.areas.append(Area(owner=pr.owner, team=pr.team, x=x, y=y, radius=a.radius, until=self.wall_t + a.time_s,
                                   damage=(a.damage * _dmg_k(pr.owner) if a.damage else pr.damage) * R.AREA_TICK_S, slow=a.slow,
                                   heal=0.0, next_t=self.wall_t, kind='dot'))
            return
        if a.destroys:
            self._destroy_radius(x, y, a.radius)
        dmg = a.damage * _dmg_k(pr.owner) if a.damage else pr.damage
        for u in units:
            if u is skip or u.team == pr.team or not u.alive or u.uid in pr.hit:
                continue
            if math.sqrt(u.dist2(x, y)) <= a.radius + u.radius * .5:
                self.damage(u, dmg, pr.owner, pr.kind, pr.dmg_p1)
                if a.slow:
                    u.slow_until = self.wall_t + 1.5
                if a.pushback:
                    self._push(u, _unit((u.x - x, u.y - y)) or (pr.dx, pr.dy), a.pushback)

    def _areas(self, t):
        keep = []
        for a in self.areas:
            if t > a.until:
                continue
            keep.append(a)
            if t + 1e-9 < a.next_t:
                continue
            a.next_t = t + R.AREA_TICK_S if a.kind == 'dot' else 1e18
            for u in self.units():
                if u.team != a.team and math.sqrt(u.dist2(a.x, a.y)) <= a.radius + u.radius * .5:
                    if a.damage:
                        self.damage(u, a.damage, a.owner, 'area', 0.0)
                    if a.slow:
                        u.slow_until = max(u.slow_until, t + R.AREA_TICK_S + DT)
        self.areas = keep

    def _summons(self, t):
        for s in self.summons:
            if not s.alive:
                continue
            sp = s.spec
            if s.spec.heal:
                for q in self.players:
                    if q.alive and q.team == s.team and math.sqrt(q.dist2(s.x, s.y)) <= sp.range:
                        q.hp = min(q.max_hp, q.hp + sp.heal * DT)
                continue
            tgt = None
            for u in self.units():
                if u.team != s.team and self.visible_to(s.team, u):
                    d = math.sqrt(u.dist2(s.x, s.y))
                    if tgt is None or d < tgt[0]:
                        tgt = (d, u)
            if tgt is None:
                continue
            d, u = tgt
            if sp.speed > 0 and d > max(sp.range, .9):
                v = _unit((u.x - s.x, u.y - s.y))
                s.x, s.y = move_circle(self.map, s.x, s.y, s.radius, v[0] * sp.speed * DT, v[1] * sp.speed * DT)
            if d <= max(sp.range, .9) + u.radius and t >= s.next_shot and sp.damage > 0:
                s.next_shot = t + sp.interval_s
                if sp.proj is not None and d > 1.5:
                    v = _unit((u.x - s.x, u.y - s.y))
                    for b in range(max(1, sp.bullets)):
                        self.projectiles.append(Projectile(owner=s, team=s.team, x=s.x, y=s.y, dx=v[0], dy=v[1], speed=sp.proj.speed,
                                                           left=max(sp.range, 1.0), total=max(sp.range, 1.0), radius=sp.proj.radius,
                                                           damage=sp.damage * s.owner.dmg_k, dmg_p1=0.0, spec=sp.proj,
                                                           kind='summon'))
                else:
                    self.damage(u, sp.damage * s.owner.dmg_k, s, 'summon', 0.0)
                    if sp.speed > 0 and sp.range < 1.0 and 'Cluster' in sp.name:   # Tick's head explodes once
                        s.alive = False
        self.summons = [s for s in self.summons if s.alive]

    # -- passive: reload, regen, timers --
    def _passive(self, p, t):
        w = p.spec.weapon
        if p.ammo < w.ammo:
            p.ammo = min(float(w.ammo), p.ammo + DT / max(.05, w.reload_s))
        if p.hp < p.max_hp and t - p.last_combat_t >= R.REGEN_DELAY_S:
            p.hp = min(p.max_hp, p.hp + R.REGEN_FRAC_S * p.max_hp * DT)
        if self.ball.owner is p:
            p.stats['ball_ticks'] += 1

    # -- ball --
    def _kick(self, p, aim, t, super_kick=False):
        b = self.ball
        u, _d = self._aim(p, aim, R.KICK_RANGE, t) if not isinstance(aim, str) else (p.facing, 0)
        b.owner = None
        b.x, b.y = p.x, p.y
        b.vx, b.vy = u[0] * R.BALL_SPEED, u[1] * R.BALL_SPEED
        b.travel_left = R.SUPER_KICK_RANGE if super_kick else R.KICK_RANGE
        b.kicker, b.repick_until, b.super_kick = p, t + R.REPICK_S, super_kick
        p.busy_until = t + R.KICK_COOLDOWN_S
        p.facing = u
        p.spawn_prot_until = -1.0
        if super_kick:
            p.super_charge = 0.0
            p.stats['supers'] += 1
        p.stats['kicks'] += 1
        self.events.append(dict(type='kick', pid=p.pid, super=super_kick))

    def _ball(self, t):
        b, m = self.ball, self.map
        if b.owner is not None:
            o = b.owner
            b.x, b.y = o.x + o.facing[0] * .3, o.y + o.facing[1] * .3
            if circle_hits(m, b.x, b.y, .05, proj=True):
                b.x, b.y = o.x, o.y
        elif b.moving:
            sp = math.hypot(b.vx, b.vy)
            dist = sp * DT
            scale = min(1.0, b.travel_left / dist) if b.travel_left > 0 else 1.0   # the kick ends exactly at its range
            dist *= scale
            n = max(1, int(math.ceil(dist / .2)))
            for _ in range(n):
                hx, hy = b.vx * scale * DT / n, b.vy * scale * DT / n
                nx = b.x + hx
                if circle_hits(m, nx, b.y, b.radius, proj=True):
                    b.vx = -b.vx
                    nx = b.x
                ny = b.y + hy
                if circle_hits(m, nx, ny, b.radius, proj=True):
                    b.vy = -b.vy
                    ny = b.y
                b.x, b.y = nx, ny
            if b.travel_left > 0:
                b.travel_left -= dist
            else:                                           # past the kick distance: rolls out and stops
                k = math.exp(-DT / R.BALL_ROLL_TAU)
                b.vx, b.vy = b.vx * k, b.vy * k
                if math.hypot(b.vx, b.vy) < R.BALL_STOP_SPEED:
                    b.vx = b.vy = 0.0
            if b.travel_left <= 0 and b.super_kick:
                b.super_kick = False
        if b.owner is None:
            self._pickup(t)
        team = R.goal_scored(m, b.x, b.y)
        if team is not None:
            self._goal(team, t)

    def _pickup(self, t):
        b = self.ball
        best = None
        for p in self.players:
            if not p.alive or (p is b.kicker and t < b.repick_until):
                continue
            lim = (R.PICKUP_DIST or (p.radius + b.radius))
            d2 = p.dist2(b.x, b.y)
            if d2 <= lim * lim and (best is None or d2 < best[0]):
                best = (d2, p)
        if best:
            p = best[1]
            if b.last_owner is not None and b.last_owner is not p:
                b.prev_owner = b.last_owner
                if b.last_owner.team == p.team and b.kicker is b.last_owner:
                    b.last_owner.stats['passes'] += 1
            b.owner, b.last_owner = p, p
            b.vx = b.vy = 0.0
            b.travel_left = 0.0
            b.kicker = None
            p.stats['pickups'] += 1
            self.events.append(dict(type='pickup', pid=p.pid))

    def _goal(self, team, t):
        self.score[team] += 1
        b = self.ball
        scorer = b.owner or b.last_owner
        pid = scorer.pid if scorer is not None and scorer.team == team else None
        if pid is not None:
            scorer.stats['goals'] += 1
            if b.prev_owner is not None and b.prev_owner.team == team and b.prev_owner is not scorer:
                b.prev_owner.stats['assists'] += 1
        self.goals.append((round(self.t, 2), team, pid))
        self.events.append(dict(type='goal', team=team, pid=pid, score=tuple(self.score)))
        b.place(*self.map.ball_spawn)
        b.owner = None
        self.projectiles, self.areas = [], []
        done, _ = R.match_result(self.score, self.t)
        if not done:
            self.pause_until = self.wall_t + R.KICKOFF_PAUSE_S
            for p in self.players:                          # nobody acts during the celebration; positions reset at the kickoff
                p.move_dir, p.volleys, p.dash = None, [], None

    # -- debug --
    def snapshot(self):
        return dict(t=round(self.t, 2), score=tuple(self.score),
                    players=[(p.pid, p.team, p.spec.key, round(p.x, 2), round(p.y, 2), round(p.hp), p.alive) for p in self.players],
                    ball=(round(self.ball.x, 2), round(self.ball.y, 2), None if self.ball.owner is None else self.ball.owner.pid))
