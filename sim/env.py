"""Multi-agent Brawl Ball environment for learned policies (later RL), on top of sim.world.

    env = BrawlBallEnv(map_name='Volltrefferpark', learners=[0, 1, 2], others='v2', seed=1)
    obs = env.reset(seed=1)                    # {pid: np.float32 vector (OBS_SIZE,)}  (+ 'grid' if grid=True: see obs_mode)
    obs, rew, done, info = env.step({pid: action for pid in env.learners})

Agents are player ids 0..5 (team 0 = pids 0-2, team 1 = pids 3-5). Pids not in `learners` are driven by a decision layer
(src/planner / src/strategy through sim.observe.Controller) or stand still ('idle').

Action per learner (in the agent's OWN view: team 1 is rotated 180 degrees like its screen, so 'up' = towards the enemy goal for
everybody): either a dict(move=(dx, dy)|None, shoot=(dx, dy)|'auto'|None, super=..., gadget=...) or a flat array
  [move_x, move_y, aim_x, aim_y, attack, auto_aim, super, gadget]  (move ignored if |move| < 0.1; buttons fire if > 0.5;
   aim length = distance in tiles for lobs; auto_aim > 0.5 uses the game's auto aim)
One env step = `frame_skip` world ticks (default 2 = 10 decisions/s): the joystick holds, buttons are pressed on the first tick.

Observation vector (float32, agent's view frame, positions relative to the agent in tiles / 10): see OBS_FIELDS.
Rewards (per agent, weights in `reward`): goal for/against (team), win/loss at the end, takedown, death, damage dealt/taken
(per 1000 hp), ball pickup. info: dict(events=[...] (world events of the step), score, t, winner)."""
import random

import numpy as np

from . import rules as R
from .observe import Controller, TerrainCache
from .world import World

DEFAULT_REWARD = dict(goal=1.0, concede=-1.0, win=1.0, loss=-1.0, takedown=.1, death=-.1, damage=.02, damage_taken=-.01, pickup=.02)

_SELF = ['x', 'y', 'vx', 'vy', 'hp', 'ammo', 'super', 'gadget_ready', 'carrying', 'alive', 'spawn_protected', 'respawn_in']
_MATE = ['dx', 'dy', 'vx', 'vy', 'hp', 'alive', 'carrying', 'visible']
_ENEMY = ['dx', 'dy', 'vx', 'vy', 'hp', 'alive', 'carrying', 'visible']
_BALL = ['dx', 'dy', 'vx', 'vy', 'free', 'mine', 'mate', 'enemy']
_GAME = ['enemy_goal_dx', 'enemy_goal_dy', 'own_goal_dx', 'own_goal_dy', 'time', 'score_diff', 'overtime', 'in_bush']
OBS_FIELDS = ([f'self.{k}' for k in _SELF] + [f'mate{i}.{k}' for i in range(2) for k in _MATE] +
              [f'enemy{i}.{k}' for i in range(3) for k in _ENEMY] + [f'ball.{k}' for k in _BALL] + [f'game.{k}' for k in _GAME])
OBS_SIZE = len(OBS_FIELDS)
GRID_R = 7                                       # egocentric grid: (2*GRID_R+1)^2 tiles, channels wall / bush / water / goal


class BrawlBallEnv:
    def __init__(self, map_name='Volltrefferpark', brawlers=None, learners=(0, 1, 2), others='v2', seed=0, frame_skip=2,
                 reward=None, grid=False, decide_every=2, latency_ticks=2, max_s=None, pool=None):
        """brawlers: (team0 keys, team1 keys) or None = random from `pool` (default tools/sim_match.POOL subset) at every reset."""
        self.map_name = map_name
        self.fixed_brawlers = brawlers
        self.learners = list(learners)
        self.others = others
        self.frame_skip = max(1, int(frame_skip))
        self.reward = dict(DEFAULT_REWARD, **(reward or {}))
        self.grid = grid
        self.decide_every, self.latency = decide_every, latency_ticks
        self.max_s = max_s
        self.pool = pool or ['shelly', 'colt', 'bull', 'brock', 'el primo', 'poco', 'piper', 'jessie', 'nita', 'barley', 'rico', 'darryl',
                             'frank', 'mortis', 'spike', 'tick', 'trunk', 'pierce', 'jae-yong', 'edgar']
        self.seed = seed
        self.world = None
        self.ctls = {}

    # -- api --
    def reset(self, seed=None):
        self.seed = self.seed + 1 if seed is None else seed
        rng = random.Random(self.seed)
        random.seed(self.seed)                       # scripted planners use the global random module
        teams = self.fixed_brawlers or (rng.sample(self.pool, 3), rng.sample(self.pool, 3))
        if self.world is None:
            self.world = World(self.map_name, teams, seed=self.seed)
        else:
            self.world.team_keys = [list(teams[0]), list(teams[1])]
            self.world.reset(self.seed)
        cache = TerrainCache(self.world, 'all', bush_mask=False)
        self.ctls = {p.pid: Controller(self.world, p.pid, self.others, decide_every=self.decide_every, latency_ticks=self.latency,
                                       terrain_cache=cache, bush_mask=False)
                     for p in self.world.players if p.pid not in self.learners and self.others not in (None, 'idle')}
        self._obs_cache = None
        return self.observe()

    def step(self, actions):
        w = self.world
        acts = {pid: self._to_world(pid, a) for pid, a in (actions or {}).items() if pid in self.learners}
        rew = {pid: 0.0 for pid in self.learners}
        events = []
        for k in range(self.frame_skip):
            tick_acts = {}
            for pid, a in acts.items():
                tick_acts[pid] = a if k == 0 else dict(move=a.get('move'))
            for pid, c in self.ctls.items():
                tick_acts[pid] = c.act()
            ev = w.step(tick_acts)
            events.extend(ev)
            if w.done or (self.max_s and w.t >= self.max_s):
                break
        for e in events:
            self._reward(e, rew)
        done = w.done or bool(self.max_s and w.t >= self.max_s)
        return self.observe(), rew, done, dict(events=events, score=tuple(w.score), t=w.t, winner=w.winner)

    # -- actions --
    def _to_world(self, pid, a):
        team = self.world.players[pid].team
        f = (lambda v: (float(v[0]), float(v[1]))) if team == 0 else (lambda v: (-float(v[0]), -float(v[1])))
        if isinstance(a, dict):
            out = {}
            for k in ('move', 'shoot', 'super', 'gadget'):
                v = a.get(k)
                out[k] = v if v is None or isinstance(v, str) else f(v)
            return out
        v = np.asarray(a, dtype=np.float64).ravel()
        mv = (v[0], v[1]) if np.hypot(v[0], v[1]) >= .1 else None
        aim = 'auto' if v[5] > .5 or np.hypot(v[2], v[3]) < 1e-3 else f((v[2], v[3]))
        return dict(move=None if mv is None else f(mv), shoot=aim if v[4] > .5 else None, super=aim if v[6] > .5 else None,
                    gadget=aim if v[7] > .5 else None)

    # -- rewards --
    def _reward(self, e, rew):
        w, rw = self.world, self.reward
        team_of = lambda pid: w.players[pid].team
        typ = e['type']
        if typ == 'goal':
            for pid in rew:
                rew[pid] += rw['goal'] if team_of(pid) == e['team'] else rw['concede']
        elif typ == 'end':
            for pid in rew:
                if e['winner'] is not None:
                    rew[pid] += rw['win'] if team_of(pid) == e['winner'] else rw['loss']
        elif typ == 'death':
            if e['pid'] in rew:
                rew[e['pid']] += rw['death']
            if e.get('by') in rew and team_of(e['by']) != team_of(e['pid']):
                rew[e['by']] += rw['takedown']
        elif typ == 'damage':
            if e.get('src') in rew:
                rew[e['src']] += rw['damage'] * e['amount'] / 1000.0
            if e.get('dst') in rew:
                rew[e['dst']] += rw['damage_taken'] * e['amount'] / 1000.0
        elif typ == 'pickup' and e['pid'] in rew:
            rew[e['pid']] += rw['pickup']

    # -- observations --
    def observe(self, pids=None):
        return {pid: self.obs_vector(pid) if not self.grid else dict(vec=self.obs_vector(pid), grid=self.obs_grid(pid))
                for pid in (self.learners if pids is None else pids)}

    def obs_vector(self, pid):
        """Structured observation (numpy float32, OBS_SIZE) of player pid in its own view frame."""
        w = self.world
        p = w.players[pid]
        mw, mh = w.map.w, w.map.h
        rot = p.team == 1
        P = (lambda x, y: (mw - x, mh - y)) if rot else (lambda x, y: (x, y))
        V = (lambda x, y: (-x, -y)) if rot else (lambda x, y: (x, y))
        px, py = P(p.x, p.y)
        b = w.ball
        o = []
        vx, vy = V(p.vx, p.vy)
        o += [px / mw, py / mh, vx / 3, vy / 3, p.hp / p.max_hp, p.ammo / max(1, p.spec.weapon.ammo), p.super_charge,
              float(p.gadget_uses > 0 and w.wall_t >= p.gadget_ready_t), float(b.owner is p), float(p.alive),
              float(p.spawn_prot_until > w.wall_t), 0.0 if p.alive or p.respawn_t is None else (p.respawn_t - w.wall_t) / R.RESPAWN_S]

        def unit_feats(u, vis):
            if not vis:
                return [0.0] * 7 + [0.0]
            ux, uy = P(u.x, u.y)
            uvx, uvy = V(u.vx, u.vy)
            return [(ux - px) / 10, (uy - py) / 10, uvx / 3, uvy / 3, u.hp / u.max_hp, float(u.alive), float(b.owner is u), 1.0]

        mates = sorted((q for q in w.players if q.team == p.team and q is not p), key=lambda q: q.slot)
        for q in mates[:2]:
            o += unit_feats(q, q.alive)
        o += [0.0] * 8 * (2 - len(mates[:2]))
        enemies = sorted((q for q in w.players if q.team != p.team), key=lambda q: q.slot)
        for q in enemies[:3]:
            o += unit_feats(q, q.alive and w.visible_to(p.team, q))
        o += [0.0] * 8 * (3 - len(enemies[:3]))
        bx, by = P(b.x, b.y)
        bvx, bvy = V(b.vx, b.vy)
        own = b.owner
        o += [(bx - px) / 10, (by - py) / 10, bvx / 8, bvy / 8, float(own is None), float(own is p),
              float(own is not None and own is not p and own.team == p.team), float(own is not None and own.team != p.team)]
        eg = w.map.goals.get('top' if p.team == 0 else 'bottom') or {}
        og = w.map.goals.get('bottom' if p.team == 0 else 'top') or {}
        gx = lambda g: (sum(g.get('pocket_cols', [9, 11])) / 2 + .5)
        egx, egy = P(gx(eg), eg.get('mouth_row', 3) + .5)
        ogx, ogy = P(gx(og), og.get('mouth_row', 29) + .5)
        o += [(egx - px) / 10, (egy - py) / 10, (ogx - px) / 10, (ogy - py) / 10, w.t / R.REGULATION_S,
              float(w.score[p.team] - w.score[1 - p.team]), float(R.in_overtime(w.score, w.t)), float(w.map.in_bush(p.x, p.y))]
        return np.asarray(o, dtype=np.float32)

    def obs_grid(self, pid):
        """Egocentric tile grid (4, 2R+1, 2R+1) uint8 in the agent's view frame: walls, bushes, water, goal pockets."""
        w = self.world
        m = w.map
        p = w.players[pid]
        n = 2 * GRID_R + 1
        g = np.zeros((4, n, n), np.uint8)
        cx, cy = int(p.x), int(p.y)
        rot = p.team == 1
        for dj in range(-GRID_R, GRID_R + 1):
            for di in range(-GRID_R, GRID_R + 1):
                i, j = (cx - di, cy - dj) if rot else (cx + di, cy + dj)
                a, b_ = dj + GRID_R, di + GRID_R
                if not (0 <= i < m.w and 0 <= j < m.h):
                    g[0, a, b_] = 1
                    continue
                g[0, a, b_] = m.move_block[j][i] and m.proj_block[j][i]
                g[1, a, b_] = m.bush[j][i]
                g[2, a, b_] = m.move_block[j][i] and not m.proj_block[j][i]
                g[3, a, b_] = j <= 3 or j >= m.h - 4
        return g
