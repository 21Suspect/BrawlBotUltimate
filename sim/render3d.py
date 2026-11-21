"""SimRenderer: a 1448x664 game-camera frame of any sim World state, seen by one player (like the real game).

  from sim.render3d import SimRenderer
  sr = SimRenderer(world)                 # stand-in figures + procedural map look (see below)
  img, gt = sr.frame(pid)                 # RGB uint8 frame, ground truth (YOLO lines in tools/make_yolo.py convention + objects)

Camera: exactly sim/observe.py (View: team 1 sees the world rotated by 180 degrees; ground centre x = field centre, y follows the
player with CAM_LEAD/CAM_MARGIN) through the pinhole camera fitted to src/camera.json (tools/models3d/gamecam.py), so every ground
point lands on the same pixel as observe.project() (the planner's world model and this picture agree).

Content: floor (striped pitch, lines, stands beyond the field), walls / crates / barrels / fences / water per tile, bushes (grass blocks,
semi-transparent where an own-team figure stands in them), goals; figures (tools/models3d stand-ins or any glTF bank) with animation
from the sim state (idle / walk / attack / super; facing = move or aim direction) at the sim collision scale; summons; projectiles
(glowing, lobs on an arc); area effects; the ball (two white arcs when free, at the carrier's feet when carried); spawn-protection
bubble; UI where the game draws it (team rings, bars with white HP number and name, own ammo bar, score boxes, timer, joystick,
attack/super/gadget/hypercharge buttons, respawn countdown when dead). Map/figure art is procedural (original), coloured after real
frames; no game assets are used.
"""
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from . import observe

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from models3d import hud, props  # noqa: E402
from models3d.gamecam import default_camera  # noqa: E402
from models3d.glrender import composite  # noqa: E402
from models3d.standin import _box, _cylinder, _sphere  # noqa: E402

W, H = 1448, 664
ATLAS_CELL = 32
CELLS = {'crate_top': 0, 'crate_side': 1, 'wall_top': 2, 'wall_side': 3, 'fence': 4, 'barrel': 5, 'bush_top': 6,
         'bush_side': 7, 'water': 8, 'post': 9, 'net': 10, 'fragile': 11, 'themed_top': 12, 'themed_side': 13}
WALL_KIND = {'Y': 'crate', 'M': 'wall', 'X': 'wall', 'I': 'wall', 'T': 'themed', 'C': 'barrel', 'B': 'fragile',
             'N': 'fence', 'E': 'fence', 'a': 'fence', 'D': 'crate'}
WALL_H = {'crate': 1.25, 'wall': 1.15, 'themed': 1.15, 'barrel': 1.0, 'fragile': .9, 'fence': .6}   # real fronts ~30 px
BUSH_H = .78


def _rgb(c):
    return tuple(int(v) for v in c)


def _atlas(seed=0):
    rng = np.random.default_rng(seed)
    n = 4
    img = np.zeros((n * ATLAS_CELL, n * ATLAS_CELL, 3), np.uint8)
    cs = ATLAS_CELL

    def cell(k, base, edge=None, edge_w=3, pattern=None):
        y0, x0 = (k // n) * cs, (k % n) * cs
        c = img[y0:y0 + cs, x0:x0 + cs]
        c[:] = base
        if edge is not None:
            c[:edge_w] = edge; c[-edge_w:] = edge; c[:, :edge_w] = edge; c[:, -edge_w:] = edge
        if pattern:
            pattern(c)
        c[:] = np.clip(c.astype(np.int16) + rng.normal(0, 3, c.shape).astype(np.int16), 0, 255)

    def chevron(c):
        cv2.polylines(c, [np.array([[8, 12], [16, 19], [24, 12]], np.int32)], False, (150, 160, 215), 2, cv2.LINE_AA)

    def blades(c):
        for _ in range(60):
            x, y = rng.integers(0, cs), rng.integers(0, cs)
            L = rng.integers(3, 7)
            col = [(30, 128, 36), (46, 146, 48), (60, 155, 56), (26, 110, 34)][rng.integers(4)]
            cv2.line(c, (int(x), int(y)), (int(x + rng.integers(-2, 3)), int(y - L)), col, 1, cv2.LINE_AA)

    def vblades(c):
        for x in range(0, cs, 3):
            L = int(rng.integers(cs // 2, cs))
            col = [(28, 126, 36), (44, 142, 48), (24, 104, 32)][rng.integers(3)]
            cv2.line(c, (x, cs - 1), (x + int(rng.integers(-2, 3)), cs - L), col, 2, cv2.LINE_AA)

    def net(c):
        for k in range(0, cs, 6):
            c[k, :] = (235, 240, 245); c[:, k] = (235, 240, 245)

    cell(CELLS['crate_top'], (174, 168, 214), (128, 120, 182))   # lit tops ~ real (208, 204, 250)
    cell(CELLS['crate_side'], (70, 78, 140), (44, 50, 96), 2, chevron)
    cell(CELLS['wall_top'], (222, 160, 60), (200, 130, 44))
    cell(CELLS['wall_side'], (246, 146, 52), (200, 100, 36), 2)
    cell(CELLS['fence'], (120, 112, 170), (80, 74, 120), 2)
    cell(CELLS['barrel'], (160, 100, 60), (110, 64, 36), 2)
    cell(CELLS['bush_top'], (34, 134, 40), None, 0, blades)
    cell(CELLS['bush_side'], (30, 118, 36), None, 0, vblades)
    cell(CELLS['water'], (70, 150, 230), (110, 190, 250), 2)
    cell(CELLS['post'], (60, 110, 220), (30, 60, 140), 2)
    cell(CELLS['net'], (210, 220, 235), None, 0, net)
    cell(CELLS['fragile'], (220, 200, 160), (170, 140, 100), 2)
    cell(CELLS['themed_top'], (190, 120, 230), (140, 80, 180))
    cell(CELLS['themed_side'], (130, 70, 170), (90, 50, 120), 2)
    return np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], 2)


def _cell_uv(name, u, v):
    k = CELLS[name]
    n = 4
    cu, cv_ = (k % n + .06 + .88 * u) / n, (k // n + .06 + .88 * v) / n
    return cu, cv_


def _box_geom(x0, y0, x1, y1, h, top, side):
    """Axis-aligned box on the ground in world coords (X right, Y down-screen, Z up) with per-face atlas UVs."""
    P, N, U, I = [], [], [], []

    def quad(ps, n, cellname):
        b = len(P)
        P.extend(ps); N.extend([n] * 4)
        U.extend([_cell_uv(cellname, 0, 0), _cell_uv(cellname, 1, 0), _cell_uv(cellname, 1, 1), _cell_uv(cellname, 0, 1)])
        I.extend([b, b + 1, b + 2, b, b + 2, b + 3])

    quad([(x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)], (0, 0, 1), top)
    quad([(x0, y1, h), (x1, y1, h), (x1, y1, 0), (x0, y1, 0)], (0, 1, 0), side)     # front (towards the camera)
    quad([(x1, y0, h), (x0, y0, h), (x0, y0, 0), (x1, y0, 0)], (0, -1, 0), side)
    quad([(x0, y0, h), (x0, y1, h), (x0, y1, 0), (x0, y0, 0)], (-1, 0, 0), side)
    quad([(x1, y1, h), (x1, y0, h), (x1, y0, 0), (x1, y1, 0)], (1, 0, 0), side)
    return np.array(P, 'f4'), np.array(N, 'f4'), np.array(U, 'f4'), np.array(I, 'i8')


def _merge(parts):
    if not parts:
        return None
    P, N, U, I, off = [], [], [], [], 0
    for p, n, u, i in parts:
        P.append(p); N.append(n); U.append(u); I.append(i + off); off += len(p)
    return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(I)


def floor_texture(m, margin=10, px=16, seed=0):
    """Pitch texture over [-margin, w+margin] x [-margin, h+margin] tiles (world orientation, team 0 view)."""
    rng = np.random.default_rng(seed)
    w, h = m.w + 2 * margin, m.h + 2 * margin
    img = np.zeros((h * px, w * px, 3), np.uint8)
    img[:] = (232, 118, 44)                                       # stands (orange) beyond the field
    noise = rng.integers(0, 4, (h, w))
    for j in range(h):
        for i in range(w):
            if noise[j, i] == 0:
                cv2.circle(img, (i * px + px // 2, j * px + px // 2), px // 3, _rgb(rng.integers(60, 200, 3)), -1)
    fx0, fy0 = margin * px, margin * px
    fx1, fy1 = (margin + m.w) * px, (margin + m.h) * px
    cv2.rectangle(img, (fx0 - px // 2, fy0 - px // 2), (fx1 + px // 2, fy1 + px // 2), (120, 120, 150), -1)
    for j in range(m.h):
        col = (66, 142, 92) if (j // 2) % 2 == 0 else (84, 158, 110)
        cv2.rectangle(img, (fx0, fy0 + j * px), (fx1 - 1, fy0 + (j + 1) * px - 1), col, -1)
    lc = (150, 200, 170)
    cv2.rectangle(img, (fx0 + px // 3, fy0 + px // 3), (fx1 - px // 3, fy1 - px // 3), lc, 2)
    cy = (fy0 + fy1) // 2
    cv2.line(img, (fx0, cy), (fx1, cy), lc, 2)
    cv2.circle(img, ((fx0 + fx1) // 2, cy), int(3 * px), lc, 2, cv2.LINE_AA)
    arr = img.astype(np.int16) + rng.normal(0, 2.5, img.shape).astype(np.int16)
    return np.concatenate([np.clip(arr, 0, 255).astype(np.uint8), np.full(img.shape[:2] + (1,), 255, np.uint8)], 2), margin


class SimRenderer:
    def __init__(self, world, bank=None, seed=0, ssaa=2, names=None, models_dir=None):
        from render_synth import FigureBank, SynthRenderer  # tools/render_synth.py
        self.w = world
        self.cam = default_camera()
        self.bank = bank or FigureBank(models_dir)
        self.sr = SynthRenderer(self.bank, self.cam, ssaa)
        rng = np.random.default_rng(seed)
        self.rng = rng
        pr = random.Random(seed)
        self.entry = {p.pid: self.bank.pick(rng) for p in world.players}
        self.names = names or {p.pid: hud.random_name(pr) for p in world.players}
        self.atlas = _atlas(seed)
        self._map = {}
        self._floor = {}
        self.last_shot, self.last_super, self.prev_ammo = {}, {}, {}
        self.last_cam = {}
        self.anim_off = {p.pid: float(rng.uniform(0, 3)) for p in world.players}

    # -------------------------------------------------------------------------------------- state tracking
    def observe_events(self):
        """Call once per world tick (after world.step) so attack/super animations can be timed."""
        t = self.w.wall_t
        for e in self.w.events:
            if e.get('type') == 'super':
                self.last_super[e['pid']] = t
            if e.get('type') == 'kick':
                self.last_shot[e['pid']] = t
        for p in self.w.players:
            a = self.prev_ammo.get(p.pid)
            if a is not None and p.ammo < a - .5:
                self.last_shot[p.pid] = t
            self.prev_ammo[p.pid] = p.ammo

    # -------------------------------------------------------------------------------------- map geometry
    def _vt(self, team, P):
        """World points (N,3) -> view coords of `team` (team 1: rotated 180 degrees)."""
        if team == 0:
            return P
        Q = P.copy()
        Q[:, 0] = self.w.map.w - P[:, 0]
        Q[:, 1] = self.w.map.h - P[:, 1]
        return Q

    def _vn(self, team, N):
        if team == 0:
            return N
        Q = N.copy(); Q[:, 0] = -N[:, 0]; Q[:, 1] = -N[:, 1]
        return Q

    def _map_geom(self, team):
        m = self.w.map
        key = (team, m.version)
        if key in self._map:
            return self._map[key]
        walls, bushes, water = [], {}, []
        for j in range(m.h):
            for i in range(m.w):
                code = m.codes[j][i]
                if m.move_block[j][i] and m.visible[j][i]:
                    if not m.proj_block[j][i]:
                        water.append(_box_geom(i, j, i + 1, j + 1, .02, 'water', 'water'))
                        continue
                    kind = WALL_KIND.get(code, 'wall')
                    hgt = WALL_H[kind]
                    top, side = {'crate': ('crate_top', 'crate_side'), 'wall': ('wall_top', 'wall_side'),
                                 'themed': ('themed_top', 'themed_side'), 'barrel': ('barrel', 'barrel'),
                                 'fragile': ('fragile', 'fragile'), 'fence': ('fence', 'fence')}[kind]
                    inset = .04 if kind != 'fence' else .3
                    if kind == 'fence':
                        walls.append(_box_geom(i, j + inset, i + 1, j + 1 - inset, hgt, top, side))
                    elif kind == 'barrel':
                        p, n, idx = _cylinder(.42, .42, hgt, 12)
                        P = np.stack([p[:, 0] + i + .5, p[:, 2] + j + .5, p[:, 1]], 1).astype('f4')
                        N = np.stack([n[:, 0], n[:, 2], n[:, 1]], 1).astype('f4')
                        U = np.array([_cell_uv('barrel', .5, .5)] * len(P), 'f4')
                        walls.append((P, N, U, idx.astype('i8')))
                    else:
                        walls.append(_box_geom(i + inset, j + inset, i + 1 - inset, j + 1 - inset, hgt, top, side))
                elif m.bush[j][i]:
                    bushes[(i, j)] = _box_geom(i - .03, j - .03, i + 1.03, j + 1.03, BUSH_H, 'bush_top', 'bush_side')
        goals = []
        for side, g in (m.goals or {}).items():
            c0, c1 = g['pocket_cols']
            row = g['mouth_row']
            top_side = side == 'top'
            y_m = row + (0.0 if top_side else 1.0)
            depth = 1.6
            y_b = y_m - depth if top_side else y_m + depth
            for x in (c0, c1 + 1):
                goals.append(_box_geom(x - .12, min(y_m, y_b), x + .12, max(y_m, y_b), 1.3, 'post', 'post'))
            goals.append(_box_geom(c0 - .12, y_m - .12, c1 + 1.12, y_m + .12, 1.42, 'post', 'post')
                         if False else _box_geom(c0, y_m - .1, c1 + 1, y_m + .1, .18, 'post', 'post'))
            goals.append(_box_geom(c0, min(y_m, y_b), c1 + 1, max(y_m, y_b), 1.25, 'net', 'net'))
        tf = lambda g: (self._vt(team, g[0]), self._vn(team, g[1]), g[2], g[3])
        res = dict(walls=_merge([tf(g) for g in walls]), water=_merge([tf(g) for g in water]),
                   bushes={k: tf(g) for k, g in bushes.items()}, goals=_merge([tf(g) for g in goals]))
        tex, margin = self._floor.get(0) or floor_texture(m)
        self._floor[0] = (tex, margin)
        x0, y0, x1, y1 = -margin, -margin, m.w + margin, m.h + margin
        Pf = np.array([(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)], 'f4')
        Uf = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], 'f4')
        res['floor'] = (self._vt(team, Pf), np.tile(np.array([0, 0, 1], 'f4'), (4, 1)), Uf, np.array([0, 1, 2, 0, 2, 3]))
        res['floor_tex'] = tex
        self._map[key] = res
        return res

    # -------------------------------------------------------------------------------------- frame
    def frame(self, pid, effects=True):
        """-> (RGB frame, gt) for player pid's view."""
        w, cam = self.w, self.cam
        me = w.players[pid]
        team = me.team
        view = observe.View(w, team)
        t = w.wall_t
        if me.alive:
            vx, vy = view.pt(me.x, me.y)
            cc = view.cam_centre(vx, vy)
            self.last_cam[pid] = cc
        else:
            cc = self.last_cam.get(pid) or view.cam_centre(*view.pt(*w.map.respawns[team][0]))
        anchor = cc
        geo = self._map_geom(team)
        items = []
        f = geo['floor']
        items.append(dict(pos=f[0], nrm=f[1], uv=f[2], idx=f[3], tex=geo['floor_tex'], unlit=.35, ambient=.9, key=.1, rim=0))
        for k in ('walls', 'goals', 'water'):
            g = geo[k]
            if g is not None:
                it = dict(pos=g[0], nrm=g[1], uv=g[2], idx=g[3], tex=self.atlas, rim=.05)
                if k == 'goals':
                    it.update(alpha=.5, blend=True, tint=(.75, .85, 1.0), tint_k=.25)
                items.append(it)
        # figures (players + summons) visible to this view
        figs = []
        own_in_bush = []
        for u in list(w.players) + list(w.summons):
            if not u.alive:
                continue
            if u.team != team and not w.visible_to(team, u):
                continue
            kind = 'me' if u is me else ('mate' if u.team == team else 'enemy')
            ux, uy = view.pt(u.x, u.y)
            if u.is_summon:
                figs.append(dict(kind=kind, spawn=True, xy=np.array([ux, uy]), hp=int(round(u.hp)), hp_frac=u.hp / u.max_hp,
                                 unit=u))
                continue
            fdx, fdy = view.vec(*(u.facing or (0, -1)))
            heading = math.atan2(fdx, fdy)
            ls, lsu = self.last_shot.get(u.pid, -9), self.last_super.get(u.pid, -9)
            if t - lsu < .7:
                anim, at = 'super', t - lsu
            elif t - ls < .4:
                anim, at = 'attack', t - ls
            elif math.hypot(u.vx, u.vy) > .2:
                anim, at = 'walk', t + self.anim_off[u.pid]
            else:
                anim, at = 'idle', t + self.anim_off[u.pid]
            in_bush = w.map.in_bush(u.x, u.y)
            fig = dict(kind=kind, xy=np.array([ux, uy]), heading=heading, anim=anim, t=at, entry=self.entry[u.pid],
                       name=self.names[u.pid], hp=int(round(u.hp)), hp_frac=u.hp / u.max_hp, unit=u,
                       scale=u.radius / .4 * .88, ammo=u.ammo if u is me else None,
                       spawn_bubble=u.spawn_prot_until > t, shield_icon=False)
            if in_bush and u.team == team:
                fig['alpha'] = .6
                own_in_bush.append((ux, uy))
            figs.append(fig)
        # bushes: semi-transparent around own-team figures standing in them
        clear = set()
        for (ux, uy) in own_in_bush:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    i, j = int(math.floor(ux)) + di, int(math.floor(uy)) + dj
                    clear.add((i, j) if team == 0 else (w.map.w - 1 - i, w.map.h - 1 - j))
        solid = _merge([g for k, g in geo['bushes'].items() if k not in clear])
        if solid is not None:
            items.append(dict(pos=solid[0], nrm=solid[1], uv=solid[2], idx=solid[3], tex=self.atlas, rim=.08))
        see = _merge([g for k, g in geo['bushes'].items() if k in clear])
        if see is not None:
            items.append(dict(pos=see[0], nrm=see[1], uv=see[2], idx=see[3], tex=self.atlas, alpha=.45, blend=True))
        # projectiles
        for pr in w.projectiles:
            if not pr.alive:
                continue
            px, py = view.pt(pr.x, pr.y)
            z = .75
            if pr.lob_T:
                fz = min(1.0, pr.lob_t / pr.lob_T)
                z = .6 + 4 * fz * (1 - fz) * 2.2
            r = max(.12, min(.35, getattr(pr, 'radius', .12) or .12))
            p, n, idx = _sphere(r * 1.3, r, r, 8, 6)
            col = (1.0, .85, .3, 1) if pr.team == team else (1.0, .35, .45, 1)
            items.append(dict(pos=(np.stack([p[:, 0], p[:, 2], p[:, 1]], 1) + [px, py, z]).astype('f4'),
                              nrm=np.stack([n[:, 0], n[:, 2], n[:, 1]], 1).astype('f4'), uv=None, idx=idx, tex=None,
                              color=col, unlit=.85))
        # ball
        b = w.ball
        ball = None
        bx, by = view.pt(b.x, b.y)
        if b.owner is not None:
            o = b.owner
            if o.alive and (o.team == team or w.visible_to(team, o)):
                fdx, fdy = view.vec(*(o.facing or (0, -1)))
                ox, oy = view.pt(o.x, o.y)
                ball = dict(xy=np.array([ox + fdx * .45, oy + fdy * .45]), arcs=False, carried=True)
        else:
            ball = dict(xy=np.array([bx, by]), arcs=True, arc_rot=t * 2.5, spin=t * 6)
        # render: static world + figures in one depth pass
        fig_items = []
        for fg in figs:
            if fg.get('spawn'):
                fig_items += props.turret_items(fg['xy'], np.random.default_rng(fg['unit'].uid))
            else:
                fig_items += self.sr.figure_items(fg)
        if ball is not None:
            fig_items.append(props.ball_item(ball['xy'], spin=ball.get('spin', 0.0)))
        layer = self.sr.gl.render(cam, items + fig_items, anchor, clear=(0, 0, 0, 1))
        img = np.ascontiguousarray(layer[..., :3])
        # ground overlays (drawn over the floor; figures re-composited on top so they stay in front)
        over = img.copy()
        for a in w.areas:
            ax, ay = view.pt(a.x, a.y)
            poly = hud.ground_ellipse(cam, (ax, ay), a.radius, anchor)
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(m, [np.round(poly * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
            col = (90, 170, 255) if a.team == team else (255, 80, 80)
            hud._blend_mask(over, m, col, .28)
        for fg in figs:
            hud.shadow(over, cam, fg['xy'], .45 if not fg.get('spawn') else .35, anchor)
        if ball is not None and not ball.get('carried'):
            hud.shadow(over, cam, ball['xy'], .36, anchor, .3)
        ring_info = {}
        for k, fg in enumerate(figs):
            r = hud.RING_R[fg['kind']] * (.8 if fg.get('spawn') else 1.0)
            ring_info[k] = hud.ring(over, cam, fg['xy'], fg['kind'], anchor, r=r)
        if ball is not None and ball.get('arcs'):
            props.ball_arcs(over, cam, ball['xy'], anchor, rot=ball['arc_rot'])
        # put rings under the figures: re-render figures alone as a mask layer
        if fig_items:
            fl = self.sr.gl.render(cam, items_depth_only(items) + fig_items, anchor)
            a = fl[..., 3:4].astype(np.float32) / 255
            img = (over.astype(np.float32) * (1 - a) + img.astype(np.float32) * a).astype(np.uint8)
            img = composite(img, outline_only(fl))
        else:
            img = over
        # UI
        objs, labels = [], []
        from render_synth import fig_box, ball_box, CLASSES
        for k, fg in enumerate(figs):
            cx, cy, rx, ry = ring_info[k]
            ui = hud.figure_ui(img, cam, fg['xy'], fg['kind'], None if fg.get('spawn') else fg['name'], fg['hp'], fg['hp_frac'],
                               anchor, ammo=fg.get('ammo'))
            if fg.get('spawn_bubble'):
                hud.spawn_bubble(img, cam, fg['xy'], anchor)
            lab = dict(x=cx / W, y=cy / H, rx=rx / W, ry=ry / H, bar_x=ui['bar_x'] / W, bar_y=ui['bar_y'] / H)
            cls = {'me': 0, 'mate': 1, 'enemy': 2}[fg['kind']]
            if fg.get('spawn'):
                cls = 4 if fg['kind'] == 'mate' else 5
            on = -.02 <= lab['x'] <= 1.02 and -.02 <= lab['y'] <= 1.02
            if on:
                objs.append((cls, fig_box(lab)))
            u = fg['unit']
            labels.append(dict(lab, cls=CLASSES[cls], kind=fg['kind'], uid=u.uid, pid=getattr(u, 'pid', None), on_screen=on,
                               in_bush=bool(w.map.in_bush(u.x, u.y)), anim=fg.get('anim'), hp=fg['hp_frac']))
        if ball is not None:
            (bpx, bpy), = cam.project([[ball['xy'][0], ball['xy'][1], .43]], anchor)[0]
            (ex, _), = cam.project([[ball['xy'][0] + .43, ball['xy'][1], .43]], anchor)[0]
            bl = dict(x=bpx / W, y=bpy / H, r=abs(ex - bpx) / W)
            if 0 <= bl['x'] <= 1 and 0 <= bl['y'] <= 1:
                objs.append((3, ball_box(bl)))
                labels.append(dict(bl, cls='ball', carried=bool(ball.get('carried'))))
        score = (w.score[team], w.score[1 - team])
        rem = max(0.0, 150.0 - w.t)
        timer = f'{int(rem // 60)}:{int(rem % 60):02d}'
        hud.static_hud(img, score, timer, super_charge=min(1.0, me.super_charge), gadget=me.gadget_uses > 0,
                       joystick=None if not me.move_dir else view.vec(*me.move_dir))
        if not me.alive and me.respawn_t is not None:
            n = max(0, int(math.ceil(me.respawn_t - t)))
            hud.text(img, f'Respawn in {n}', (W / 2, H * .42), 40, (255, 255, 255), stroke=3)
        if w.in_pause:
            hud.text(img, 'GOAL!', (W / 2, H * .35), 64, (255, 230, 80), stroke=4)
        from render_synth import yolo_lines
        gt = dict(t=t, pid=pid, cam=list(cc), yolo=yolo_lines(objs), objects=labels)
        return img, gt


def items_depth_only(items):
    """Static items as invisible depth occluders (alpha 0): figures behind walls/bushes stay hidden in the mask pass."""
    out = []
    for it in items:
        if it.get('blend'):
            continue
        d = dict(it)
        d['alpha'] = 0.0
        d['color'] = (0, 0, 0, 1.0)
        out.append(d)
    return out


def outline_only(layer):
    o = props.outline_layer(layer, 1)
    o = o.astype(np.int16)
    o[..., :3] -= layer[..., :3].astype(np.int16)
    o[..., 3] -= layer[..., 3].astype(np.int16)
    return np.clip(o, 0, 255).astype(np.uint8)
