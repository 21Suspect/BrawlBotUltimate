"""World state -> the bot's perception dict for one player, and the bot's decision dict -> world actions.

    obs = Observer(world, pid)                 # perception for player pid (screen fractions of the 1448x664 frame)
    res = obs.perceive()                       # dict like perception.Perception.process() (+ tracker/ball fields)
    ctl = Controller(world, pid, 'v2')         # src/planner.Planner ('v2') or src/strategy.Strategy ('v1'), unchanged
    action = ctl.act()                         # call once per world tick -> dict(move, shoot, super, gadget) in WORLD vectors

Projection: src/camera.py (perspective homography fitted on live frames: ground tiles relative to the ground point under the screen
centre -> screen). The camera ground centre follows the controlled player: x stays at the field centre (the 21-tile field is narrower
than the ~28-34 tiles the view shows), y follows the player clamped to the field +- CAM_MARGIN. Team 1 (top) sees the world rotated
by 180 degrees like in the game (local team always at the bottom), so decision layers always attack screen-up.

Controller emulates src/bot.py around decide(): decision rate, latency, shot rate limit (0.45 s), auto-aim taps, ability buttons
(v2: out['use'] with 1 s gaps; v1: out['ability'] with the ready/gap logic of bot._use_abilities), stuck detection -> start_escape."""
import math
import sys

import numpy as np

from . import data
from . import rules as R

SRC = str(data.ROOT / 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)                     # src modules import each other by bare name (import scene, camera, ...)

import camera                                   # noqa: E402  (src/camera.py)
import maploc                                   # noqa: E402  (src/maploc.py: map localization result like live)

FW, FH = float(camera.FW), float(camera.FH)     # 1448 x 664
_H = [[float(v) for v in row] for row in camera.H]
CAM_MARGIN = 1.5                                # est: tiles the view may extend beyond the field ends (live replays: ~1.4)
CAM_LEAD = .7                                   # est: camera centre this far ahead (screen-up) of the player: live replays show
                                                # me.y median 0.538 of the frame (51k frames in logs/replays)
VIEW_UP = -camera.ground(.5, 0.0)[1]            # ~9.7 tiles visible above the camera centre (homography)
VIEW_DOWN = camera.ground(.5, 1.0)[1]           # ~8.2 tiles below

# tracker.py figure geometry (screen fractions): hit ellipse and health bar relative to the feet point
_T = dict(RX=.62, RY=.42, BAR_STD_W=.042, ME_BAR_W=.047, FEET_DY=1.32, ME_FEET_DY=.168)
FIG_RX, FIG_RY = _T['RX'] * _T['BAR_STD_W'], _T['RY'] * _T['BAR_STD_W'] * FW / FH
ME_RX, ME_RY = _T['RX'] * _T['ME_BAR_W'], _T['RY'] * _T['ME_BAR_W'] * FW / FH
BAR_DY, ME_BAR_DY = _T['FEET_DY'] * _T['BAR_STD_W'] * FW / FH, _T['ME_FEET_DY']
MASK_W, MASK_H = 362, 166                       # scene.find_bushes mask size (1448x664 / 4)
MEMORY_S, PREDICT_S, STALE_TAU = 2.0, 1.0, .5    # tracker.py: lost enemies are kept (stale=True) this long
CAM_Q = .05                                     # camera y quantisation for the terrain cache (tiles, ~2 px)
MASK_Q = .25


def project(gx, gy):
    """Ground tiles relative to the camera centre -> screen fractions (same as camera.screen, with Python floats for speed)."""
    h = _H
    d = h[2][0] * gx + h[2][1] * gy + h[2][2]
    return (h[0][0] * gx + h[0][1] * gy + h[0][2]) / d / FW, (h[1][0] * gx + h[1][1] * gy + h[1][2]) / d / FH


# linearisation at the screen centre: the perception's 'cam' (summed background shift in px) for a camera centre (cx, cy)
_E = 1e-3
_J = ((project(_E, 0)[0] - .5) / _E * FW, (project(0, _E)[1] - .5) / _E * FH)


class View:
    """World <-> view coordinates of one team (team 1: rotated 180 degrees) and the camera of one player."""

    def __init__(self, world, team):
        self.w, self.team = world, team
        self.mw, self.mh = world.map.w, world.map.h

    def pt(self, x, y):
        return (x, y) if self.team == 0 else (self.mw - x, self.mh - y)

    def vec(self, dx, dy):
        return (dx, dy) if self.team == 0 else (-dx, -dy)

    def cam_centre(self, vx, vy):
        cy = min(max(vy - CAM_LEAD, VIEW_UP - CAM_MARGIN), self.mh - VIEW_DOWN + CAM_MARGIN)
        return self.mw / 2.0, cy


class TerrainCache:
    """Wall polygons / bush masks in screen fractions per (team view, quantised camera y, map version). Entries are never evicted:
    strategy.Strategy._walls caches its mask by id(terrain), so a freed dict whose id gets reused would give a stale mask."""

    def __init__(self, world, walls='all', bush_mask=True):
        self.w, self.mode, self.bush_mask = world, walls, bush_mask
        self.cache, self.masks = {}, {}
        self._runs = {}

    def _tile_runs(self, team, version):
        """Horizontal runs of wall / bush tiles in view coordinates: lists of (x0, x1, y) (tile units)."""
        key = (team, version)
        if key in self._runs:
            return self._runs[key]
        m = self.w.map
        walls, bushes = [], []
        flag = m.visible if self.mode == 'visible' else m.move_block
        for j in range(m.h):
            for src, out in ((flag, walls), (m.bush, bushes)):
                i = 0
                while i < m.w:
                    if src[j][i]:
                        i0 = i
                        while i < m.w and src[j][i]:
                            i += 1
                        out.append((i0, i, j))
                    else:
                        i += 1
        if team == 1:
            walls = [(m.w - x1, m.w - x0, m.h - 1 - y) for x0, x1, y in walls]
            bushes = [(m.w - x1, m.w - x0, m.h - 1 - y) for x0, x1, y in bushes]
        self._runs[key] = (walls, bushes)
        return walls, bushes

    def get(self, team, cx, cy):
        q = round(cy / CAM_Q)
        key = (team, q, self.w.map.version)
        t = self.cache.get(key)
        if t is not None:
            return t
        cyq = q * CAM_Q
        walls, bushes = self._tile_runs(team, self.w.map.version)
        lo, hi = cyq - VIEW_UP - 1.5, cyq + VIEW_DOWN + 1.5
        polys = []
        for x0, x1, y in walls:
            if lo <= y <= hi:
                polys.append(self._quad(x0, x1, y, y + 1, cx, cyq))
        if self.mode != 'visible':                      # field border = wall (arena edge)
            mw, mh = self.w.map.w, self.w.map.h
            y0, y1 = max(lo, -14.0), min(hi, mh + 14.0)
            if y1 > y0:
                polys.append(self._quad(-14, 0, y0, y1, cx, cyq))
                polys.append(self._quad(mw, mw + 14, y0, y1, cx, cyq))
            if lo < 0:
                polys.append(self._quad(-14, mw + 14, max(lo, -14.0), 0, cx, cyq))
            if hi > mh:
                polys.append(self._quad(-14, mw + 14, mh, min(hi, mh + 14.0), cx, cyq))
        t = dict(walls=polys, drums=[], bushes=self._mask(team, cx, cy, bushes) if self.bush_mask else None,
                 bush_polys=[self._quad(x0, x1, y, y + 1, cx, cyq) for x0, x1, y in bushes if lo <= y <= hi],
                 map=self.w.map.id, sim=True)
        self.cache[key] = t
        return t

    @staticmethod
    def _quad(x0, x1, y0, y1, cx, cy):
        return [project(x0 - cx, y0 - cy), project(x1 - cx, y0 - cy), project(x1 - cx, y1 - cy), project(x0 - cx, y1 - cy)]

    def _mask(self, team, cx, cy, bushes):
        import cv2
        q = round(cy / MASK_Q)
        key = (team, q, self.w.map.version)
        m = self.masks.get(key)
        if m is None:
            cyq = q * MASK_Q
            m = np.zeros((MASK_H, MASK_W), np.uint8)
            pts = [np.array([[p[0] * MASK_W, p[1] * MASK_H] for p in self._quad(x0, x1, y, y + 1, cx, cyq)], np.int32)
                   for x0, x1, y in bushes if cyq - VIEW_UP - 1 <= y <= cyq + VIEW_DOWN + 1]
            if pts:
                cv2.fillPoly(m, pts, 255)
            self.masks[key] = m
        return m


class Observer:
    """Perception of one player (what src/perception.Perception.process returns for a live frame)."""

    def __init__(self, world, pid, walls='all', owner_labels='perception', terrain_cache=None, memory=True, bush_mask=True, map_info=False):
        self.w, self.pid = world, pid
        self.loc = None
        if map_info:                                    # live: perception identifies + localizes the map (maploc) -> goal vectors, grid
            try:
                self.loc = maploc.MapLocalizer(world.map.id, flip=world.players[pid].team == 1)
                self.loc.flip_votes = [self.loc.flip] * 30
                self.loc.score = .7
            except KeyError:
                self.loc = None
        self.p = world.players[pid]
        self.view = View(world, self.p.team)
        self.terrain = terrain_cache or TerrainCache(world, walls, bush_mask)
        # src/ball.py now reports 'mate'/'enemy' (fixed Nov 19) -> 'perception' and 'planner' labels are the same
        self.labels = dict(me='me', mates='mate', enemies='enemy') if owner_labels == 'perception' else \
            dict(me='me', mates='mate', enemies='enemy')
        self.memory = memory
        self.mem = {}                                   # enemy uid -> (t_seen, wx, wy, wvx, wvy, in_bush, figure template)
        self.safety_v = None
        self.cam_c = None

    # -- geometry --
    def _screen(self, x, y):
        vx, vy = self.view.pt(x, y)
        return project(vx - self.cam_c[0], vy - self.cam_c[1])

    def _svel(self, x, y, wvx, wvy):
        """World velocity (tiles/s) at world point -> screen fractions per second (linearised over 0.1 s like planner._tiles_per_s)."""
        if not wvx and not wvy:
            return 0.0, 0.0
        a = self._screen(x, y)
        b = self._screen(x + wvx * .1, y + wvy * .1)
        return (b[0] - a[0]) / .1, (b[1] - a[1]) / .1

    def ground_vec_to_world(self, v):
        """Decision tile vector (ground tiles in the player's view) -> world vector."""
        return self.view.vec(float(v[0]), float(v[1]))

    def _fig(self, u, me=False):
        x, y = self._screen(u.x, u.y)
        vx, vy = self._svel(u.x, u.y, u.vx, u.vy)
        if me:
            return dict(x=x, y=y, rx=ME_RX, ry=ME_RY, bar_x=x, bar_y=y - ME_BAR_DY, vx=vx, vy=vy)
        t = self.w.wall_t
        return dict(x=x, y=y, rx=FIG_RX, ry=FIG_RY, bar_x=x, bar_y=y - BAR_DY, vx=vx, vy=vy, hp=round(u.hp / u.max_hp, 3), conf=1.0,
                    id=u.uid + 1, in_bush=self.w.map.in_bush(u.x, u.y), spawn=bool(u.is_summon), shield=u.spawn_prot_until > t)

    @staticmethod
    def on_screen(f, pad=0.0):
        return -pad <= f['x'] <= 1 + pad and -pad <= f['y'] <= 1 + pad

    # -- perception --
    def perceive(self):
        w, p, t = self.w, self.p, self.w.wall_t
        if not p.alive:
            return dict(battle=True, me=None, mates=[], enemies=[], ball=None, hp=None, terrain=None, safety=None, cam=(0.0, 0.0), t=t,
                        sim=dict(pid=self.pid, dead=True))
        vx, vy = self.view.pt(p.x, p.y)
        self.cam_c = self.view.cam_centre(vx, vy)
        me = self._fig(p, me=True)
        mates, enemies = [], []
        seen = set()
        for u in w.units():
            if u is p:
                continue
            f = self._fig(u)
            if not self.on_screen(f):
                continue
            if u.team == p.team:
                mates.append((math.hypot(u.x - p.x, u.y - p.y), f))
            elif w.visible_to(p.team, u):
                enemies.append((math.hypot(u.x - p.x, u.y - p.y), f))
                seen.add(u.uid)
                if self.memory:
                    self.mem[u.uid] = (t, u.x, u.y, u.vx, u.vy, f['in_bush'], f)
        mates = [f for _d, f in sorted(mates, key=lambda x: x[0])][:2]
        enemies = [f for _d, f in sorted(enemies, key=lambda x: x[0])][:3]
        if self.memory:                                 # tracker memory: lost enemies stay a while at the predicted spot (stale)
            for uid, (ts, x, y, wvx, wvy, bush, f0) in list(self.mem.items()):
                age = t - ts
                if uid in seen:
                    continue
                if age > MEMORY_S:
                    del self.mem[uid]
                    continue
                if len(enemies) >= 3:
                    break
                k = 0.0 if bush else STALE_TAU * (1 - math.exp(-min(age, PREDICT_S) / STALE_TAU))
                f = dict(f0)
                f['x'], f['y'] = self._screen(x + wvx * k, y + wvy * k)
                f['bar_x'], f['bar_y'] = f['x'], f['y'] - BAR_DY
                f['x'], f['y'] = min(1.0, max(0.0, f['x'])), min(1.0, max(0.0, f['y']))
                f['vx'] = f['vy'] = 0.0 if bush else f['vx']
                f['stale'] = True
                enemies.append(f)
        ball = self._ball()
        hp = p.hp / p.max_hp
        terrain = self.terrain.get(p.team, *self.cam_c)
        dm = [math.hypot(u.x - p.x, u.y - p.y) for u in w.players if u.team == p.team and u is not p and u.alive]
        de = [math.hypot(u.x - p.x, u.y - p.y) for u in w.players if u.team != p.team and u.alive and w.visible_to(p.team, u)]
        sf = _safety(sorted(dm), sorted(de), hp)
        self.safety_v = sf if self.safety_v is None else .6 * self.safety_v + .4 * sf
        cam = (FW * .5 - _J[0] * self.cam_c[0], FH * .5 - _J[1] * self.cam_c[1])
        res = dict(battle=True, me=me, mates=mates, enemies=enemies, ball=ball, hp=hp, terrain=terrain, safety=self.safety_v,
                   cam=cam, t=t, spawns={'mates': [], 'enemies': []}, screen='battle',
                   dist=dict(mates=dm, enemies=de, ball=None if ball is None else math.hypot(w.ball.x - p.x, w.ball.y - p.y)),
                   sim=dict(pid=self.pid, team=p.team, ammo=p.ammo, super=p.super_charge, gadgets=p.gadget_uses))
        rs = R.RESPAWN_S if hasattr(R, 'RESPAWN_S') else 7.0
        res['down'] = dict(enemies=sum(1 for u in w.players if u.team != p.team and not u.alive),      # live: deaths seen on screen
                           mates=sum(1 for u in w.players if u.team == p.team and u is not p and not u.alive), respawn_s=rs)
        if self.loc is not None:
            loc = self.loc
            loc.cam = self.cam_c
            eg, og = loc.enemy_goal(), loc.own_goal()
            res.update(loc=loc, me_map=(vx, vy), goal_vec=(eg[0] - vx, eg[1] - vy), own_goal_vec=(og[0] - vx, og[1] - vy),
                       map=dict(key=loc.key, name=w.map.name, score=loc.score, flip=loc.flip, cam=loc.cam, stable=True))
        return res

    def _ball(self):
        w, p = self.w, self.p
        b = w.ball
        x, y = self._screen(b.x, b.y)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return None
        bvx, bvy = (b.owner.vx, b.owner.vy) if b.owner is not None else (b.vx, b.vy)
        vx, vy = self._svel(b.x, b.y, bvx, bvy)
        r_px = math.hypot(*(np.subtract(self._screen(b.x + R.BALL_RADIUS, b.y), (x, y)))) * FW
        if b.owner is None:
            owner, state, free = None, 'seen', True
        else:
            owner = self.labels['me'] if b.owner is p else self.labels['mates'] if b.owner.team == p.team else self.labels['enemies']
            state, free = 'held', False
        return dict(x=x, y=y, r=r_px, vx=vx, vy=vy, state=state, owner=owner, free=free)


def _safety(dist_mates, dist_enemies, hp=None):
    """scene.safety (copied to avoid importing cv2-heavy scene at module import; identical formula)."""
    thr = min(1.0, sum(1 / (1 + (d / 5.0) ** 2) for d in dist_enemies[:3]) / 3)
    sup = min(1.0, sum(1 / (1 + (d / 5.0) ** 2) for d in dist_mates[:2]) / 2)
    danger = thr * (1 - 0.5 * sup)
    base = 0.7 + 0.3 * sup
    if hp is not None:
        danger = min(1.0, danger * (1 + (1 - hp)))
        base *= 0.45 + 0.55 * hp
    return 100.0 * (1 - danger) * base


# ---- decision layer adapter ---------------------------------------------------------------------------------------------------
STUCK_MOVE_S, STUCK_MOVE_TILES, STUCK_CONSISTENT = 2.5, 1.0, .6     # bot.py
SHOT_GAP_S = .45                                                    # bot.py: at most one shot touch per 0.45 s


def _speedups():
    """Sim-only, behaviour-preserving speed-up: src/brawlers.find() runs a difflib fuzzy match over all brawler keys on EVERY
    planner.decide() (Planner.profile) - ~0.4 ms, 65 % of a v2 decision. It is a pure function of the name, so it is memoised here."""
    import functools
    import brawlers
    if not hasattr(brawlers.find, 'cache_info'):
        brawlers.find = functools.lru_cache(maxsize=1024)(brawlers.find)


def make_layer(name):
    """'v2' -> planner.Planner(), 'v1' -> strategy.Strategy(), 'v1c' -> Strategy with cfg classic=True, 'idle' -> None."""
    import planner
    import strategy
    _speedups()
    name, *flags = name.split('-')                       # 'v2m-nokit': flags after '-'
    if name.endswith('m') and name not in ('none',):
        name = name[:-1]                                 # 'v2m': same layer, perception with map localization (Controller)
    if name in ('v2', 'planner'):
        pl = planner.Planner()
        if 'nokit' in flags:
            pl.use_kit = False                           # A/B: without the game-data brawler kits (sim only)
        if 'oldaim' in flags:
            pl.use_aim = False                           # A/B: plain intercept lead, no hit-chance gate
        if 'norules' in flags or 'noadv' in flags:
            pl.use_adv = False                           # A/B: without the numbers advantage (enemies / mates taken down)
        if 'norules' in flags or 'noregen' in flags:
            pl.use_regen = False                         # A/B: without stepping back to regenerate
        return pl
    if name in ('v1', 'v1c', 'strategy'):
        return strategy.Strategy()
    if name in ('orig', 'original', 'v0'):               # the friend's original decision logic (commit afdf77d), untouched
        import importlib.util
        from pathlib import Path as _P
        spec = importlib.util.spec_from_file_location('original_loader', _P(__file__).resolve().parents[1] / 'tools' / 'original.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.load(['strategy'])['strategy'].Strategy()
    if name in ('idle', 'none'):
        return None
    raise ValueError(f'unknown decision layer {name!r}')


class Controller:
    """Drives one sim player with an unchanged decision layer (src/planner.Planner or src/strategy.Strategy)."""

    def __init__(self, world, pid, layer='v2', decide_every=2, latency_ticks=2, owner_labels='perception', walls='all',
                 terrain_cache=None, bush_mask=True, phase=None):
        self.w, self.pid = world, pid
        self.layer_name = layer
        self.strat = make_layer(layer)
        p = world.players[pid]
        self.cfg = dict(brawler=p.spec.key, attack=(0.0, -1.0), gadget=1)   # the sim equips the first gadget (sim/data.py)
        if layer == 'v1c':
            self.cfg['classic'] = True
        self.obs = Observer(world, pid, walls=walls, owner_labels=owner_labels, terrain_cache=terrain_cache, bush_mask=bush_mask,
                            map_info=layer.split('-')[0].endswith('m') and layer != 'none')
        self.every = max(1, int(decide_every))
        self.latency = max(0, int(latency_ticks))
        self.phase = pid % self.every if phase is None else phase
        self.queue = []                                  # [(apply_tick, action)]
        self.move = None                                 # current joystick (world vector)
        self.last = dict(shoot=-1e9, super=-1e9, gadget=-1e9, hyper=-1e9)
        self.wp = []                                     # stuck detection window
        self.cmd_since = None
        self.n_decide = 0
        self.last_d = None
        self.errors = 0

    def _lead(self):
        team = self.w.players[self.pid].team
        return self.w.score[team] - self.w.score[1 - team]

    def act(self):
        """Call once per world tick (before world.step). Returns this tick's world action."""
        w, p = self.w, self.w.players[self.pid]
        tick = w.tick
        if self.strat is not None and p.alive and not w.in_pause and tick % self.every == self.phase:
            a = self._decide()
            if a is not None:
                self.queue.append((tick + self.latency, a))
        if not p.alive or w.in_pause:
            self.move = None
            self.queue = [q for q in self.queue if q[0] > tick] if p.alive else []
        out = dict(move=self.move, shoot=None, super=None, gadget=None)
        due = [a for k, a in self.queue if k <= tick]
        self.queue = [(k, a) for k, a in self.queue if k > tick]
        for a in due:                                    # latest decision sets the joystick; taps are kept
            self.move = a['move']
            out['move'] = self.move
            for key in ('shoot', 'super', 'gadget'):
                if a.get(key) is not None:
                    out[key] = a[key]
        return out

    def _decide(self):
        w, p = self.w, self.w.players[self.pid]
        now = w.wall_t
        tr = self.obs.perceive()
        if not tr.get('me'):
            return None
        terrain = tr['terrain']
        ctx = dict(lead=self._lead())
        d = self.strat.decide(tr, terrain, self.cfg, now, tr.get('safety'), ctx)
        self.n_decide += 1
        if self._stuck(now, tr, d.get('move'), d):
            d = self.strat.decide(tr, terrain, self.cfg, now, tr.get('safety'), ctx)
        self.last_d = d
        a = dict(move=None, shoot=None, super=None, gadget=None)
        mv = d.get('move')
        if mv is not None and math.hypot(mv[0], mv[1]) > 1e-6:
            a['move'] = self.obs.ground_vec_to_world(mv)
        sh = d.get('shoot')
        if sh is not None and now - self.last['shoot'] > SHOT_GAP_S:
            auto = d.get('aim_mode') == 'auto' if 'aim_mode' in d else (d.get('near_d', 99) < 99)
            if auto and not d.get('carry') and not d.get('passing'):
                a['shoot'] = 'auto'
            else:
                a['shoot'] = self.obs.ground_vec_to_world(sh)
            self.last['shoot'] = now
            if hasattr(self.strat, 'note_shot'):
                self.strat.note_shot()
        name, aim = self._ability(d, now, p)
        if name in ('super', 'gadget'):
            a[name] = 'auto' if aim is None else self.obs.ground_vec_to_world(aim)
        return a

    def _ready(self, p, now):
        return dict(super=p.super_charge >= 1.0, gadget=p.gadget_uses > 0 and now >= p.gadget_ready_t, hyper=False)

    def _ability(self, d, now, p):
        ready = self._ready(p, now)
        if 'use' in d:                                   # planner v2 (bot._use_planned)
            for u in d.get('use') or []:
                name = u['button']
                if ready.get(name) is False or now - self.last.get(name, -1e9) < (11.0 if name == 'hyper' else 1.0):
                    continue
                self.last[name] = now
                if hasattr(self.strat, 'note_use'):
                    self.strat.note_use(name, now)
                return name, u.get('aim')
            return None, None
        if not d.get('ability'):                          # strategy v1 (bot._use_abilities)
            return None, None
        order = (('gadget', 8.0), ('super', 6.0), ('hyper', 11.0)) if d.get('hurt') else (('super', 6.0), ('gadget', 8.0), ('hyper', 11.0))
        for name, every in order:
            r = ready.get(name)
            gap = 1.5 if r else every
            if r is False or now - self.last[name] <= gap:
                continue
            self.last[name] = now
            return name, None
        return None, None

    def _stuck(self, now, tr, mv, d):
        """bot._check_stuck: moving command for 2.5 s but < 1 tile of world motion in a consistent direction -> start_escape."""
        p = self.w.players[self.pid]
        if mv is None or d.get('why') == 'befreien' or not hasattr(self.strat, 'start_escape'):
            self.wp.clear()
            self.cmd_since = None
            return False
        if self.cmd_since is None:
            self.cmd_since = now
        n = math.hypot(mv[0], mv[1]) or 1.0
        self.wp.append((now, p.x, p.y, mv[0] / n, mv[1] / n))
        self.wp = [q for q in self.wp if now - q[0] <= STUCK_MOVE_S + .2]
        if now - self.cmd_since < STUCK_MOVE_S or len(self.wp) < 8:
            return False
        win = [q for q in self.wp if now - q[0] <= STUCK_MOVE_S]
        if len(win) < 8 or win[0][0] > now - STUCK_MOVE_S + .8:
            return False
        if math.hypot(win[-1][1] - win[0][1], win[-1][2] - win[0][2]) >= STUCK_MOVE_TILES:
            return False
        r = math.hypot(sum(q[3] for q in win) / len(win), sum(q[4] for q in win) / len(win))
        if r < STUCK_CONSISTENT:
            self.cmd_since = now - STUCK_MOVE_S / 2
            return False
        self.strat.start_escape(now, mv, self.strat._walls(tr['terrain']), tr['me'])
        self.cmd_since = None
        self.wp.clear()
        return True
