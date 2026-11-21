"""Decision layer v2: competing plans with utilities + commitment, prediction-based aiming, ability use from per-brawler profiles.

Why: the rule chain in strategy.py (if flee / elif carry / elif ...) flip-flopped (~12 action switches per minute live), mostly rushed in,
walked into fire to fetch the ball, never led its shots and used supers/gadgets by a 'enemy within ~5 tiles' rule. Here every candidate plan
gets a utility from the situation, the running plan gets a commitment bonus and a minimum duration, movement is the plan's direction plus
dodging/strafing and team spacing, shots aim at the predicted intercept point, and abilities follow src/ability_profiles.json.

Same interface as strategy.Strategy.decide (the bot can switch with cfg['planner'] = 'v1' / 'v2'), plus:
  out['aim_mode']  'manual' (drag-aim at out['shoot']) or 'auto' (tap: the game aims) – melee/cone/area attacks use auto
  out['use']       list of ability actions: dict(button='super'|'gadget'|'hyper', aim=(dx, dy) or None)
  out['ctx']       inputs and all plan utilities (logged every tick -> tools/judge.py, tools/live.py)
All vectors are tile vectors on the ground (x right, y down); see strategy.tile_vec."""
import json
import math
import os
import random
from pathlib import Path

import brawlers
import camera
import aim as aimmod
import gamedata
import kit
import ranges
import strategy
from strategy import TW, VY, FY, tile_vec

PROFILES = Path(__file__).with_name('ability_profiles.json')
COMMIT_BONUS = .25             # utility bonus for the plan we are already doing
MIN_HOLD_S = .8                # a plan runs at least this long unless something urgent happens
LATENCY_S = .09                # frame capture -> touch arrives (measured ~60 ms decision lag + touch delay)
DEFAULT_PROJ_SPEED = 11.0      # tiles/s when the profile does not say
ENEMY_THREAT_RANGE = 6.5       # enemies' brawlers are unknown: assume this attack range
KICK_FREE = 5.0                # kick the ball forward only if this many tiles in front are free of walls
KICK_RANGE = 8.0               # data/game/brawl_ball.json: kick 8 tiles (super kick 12), the ball cannot pass walls
STRAFE_PERIOD = (.45, 1.0)     # randomised strafe direction changes (natural, hard to hit)
URGENT_PLANS = ('retreat', 'carry')
VERSION = 'v3.1'               # v3.1: aim.py (fitted lead 70 %, hit-chance gate, online calibration); v3.0: maploc/kits/rules               # recorded in replays (A/B reports); v2.1: Brawl-Ball priority + plan memory (live: 63 plan switches/min in v2)
BALL_MEMORY_S = 1.0            # a briefly vanished ball keeps 'get_ball' / 'carry' alive this long
IMMEDIATE_THREAT = 2.5         # tiles: while fetching the ball only enemies this close are worth a fight
RETREAT_HP = float(os.environ.get('BB_RETREAT_HP', .3))        # base health fraction to retreat at (tuned in the simulator)
OUTNUMBER_T = float(os.environ.get('BB_OUTNUMBER', 1.2))        # threat above this (+ teammates nearby) -> retreat (sim sweep: 1.2 best, 0.583/0.585 vs v1)
ENGAGE_ROLES = ('tank', 'assassin')   # short-range brawlers must close in (live: Trunk camped in the enemy goal / walked away)
LAST_BALL_S = 8.0              # 'position' heads to where the ball was last seen (world coordinates) for this long
REGEN_HP = .55                 # below this health and nobody threatening: step back and let health regenerate (3 s without combat,
                               # then ~13 %/s - data/game/rules.json health_regen) instead of re-engaging half dead
ADV_FIGHT = .12                # per player of numbers advantage (enemies taken down minus mates taken down): fight utility bonus
BALL_HALF_W = .3               # tiles: half the ball width for wall checks of kick paths (ball radius 0.4, a little slack)
BUMP_RADIUS = .75              # tiles: invisible obstacle remembered where we got stuck (arena border, stands, goal structures)
BUMP_MAX = 40


_PROFILES_MTIME = None


def _load_profiles():
    try:
        return json.loads(PROFILES.read_text()).get('brawlers', {})
    except (OSError, ValueError):
        return {}


def _profiles():
    """Profiles, reloaded when src/ability_profiles.json changes (no app restart needed)."""
    global _PROFILES_MTIME
    try:
        m = PROFILES.stat().st_mtime
    except OSError:
        m = None
    if Planner.profiles is None or m != _PROFILES_MTIME:
        Planner.profiles, _PROFILES_MTIME = _load_profiles(), m
    return Planner.profiles


def _norm(v):
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n) if n > 1e-6 else (0.0, 0.0)


def _tiles_per_s(f):
    """Velocity of a figure (fractions of the frame per second, world motion from tracker.WorldTracker) -> tiles per second,
    through the camera model at the figure's screen position (perspective: the same pixel speed is more tiles/s higher up)."""
    vx, vy = f.get('vx') or 0.0, f.get('vy') or 0.0
    if not vx and not vy:
        return 0.0, 0.0
    dt = .1
    a = camera.ground(f['x'], f['y'])
    b = camera.ground(f['x'] + vx * dt, f['y'] + vy * dt)
    return (b[0] - a[0]) / dt, (b[1] - a[1]) / dt


def intercept(p, v, speed, latency=LATENCY_S):
    """Aim point for a projectile of `speed` (tiles/s) at a target at p (tile vector from me) moving with v (tiles/s). Returns the
    vector to aim at (falls back to the current position when no solution)."""
    px, py = p[0] + v[0] * latency, p[1] + v[1] * latency
    if not speed:
        return px, py
    a = v[0] ** 2 + v[1] ** 2 - speed ** 2
    b = 2 * (px * v[0] + py * v[1])
    c = px ** 2 + py ** 2
    t = None
    if abs(a) < 1e-9:
        t = -c / b if abs(b) > 1e-9 else None
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            r = math.sqrt(disc)
            ts = [x for x in ((-b - r) / (2 * a), (-b + r) / (2 * a)) if x > 0]
            t = min(ts) if ts else None
    if t is None or t > 2.5:
        return px, py
    return px + v[0] * t, py + v[1] * t


class Planner(strategy.Strategy):
    """Plans: carry, get_ball, escort, defend, fight, retreat, position. Reuses walls/steering/escape/turn limit from Strategy."""

    profiles = None

    def reset(self):
        super().reset()
        self.plan, self.plan_since, self.plan_target = None, -1e9, None
        self.strafe, self.strafe_until = 1.0, 0.0
        self.ammo, self.ammo_t = 3.0, None
        self.last_use = {}
        self.bumps = []                                          # world points (px) of invisible obstacles found by getting stuck
        if getattr(self, 'aimer', None) is not None:
            self.aimer.save()
        self.aimer = aimmod.Aimer()
        self._last_sol, self._now = None, 0.0
        self._cam = (0.0, 0.0)
        _profiles()

    # ---- knowledge about our brawler ----------------------------------------------------------
    def profile(self, name):
        """Everything we know about our brawler. Numbers, attack/super kinds and both gadgets come from the game files (kit.py); the
        hand-written src/ability_profiles.json adds role, preferred distance and tactical 'use_when' notes where it agrees."""
        key = brawlers.find(name) if name else None
        p = (_profiles() or {}).get(key) or {}
        info = brawlers.get(name) if name else {}
        k = kit.kit(name) if name and getattr(self, 'use_kit', True) else {}
        gd = gamedata.brawler(name)                              # ground truth from the game files (data/game) beats estimates
        att = dict(p.get('attack') or {})
        ka = k.get('attack') or {}
        for src, dst in (('range', 'range'), ('projectile_speed', 'projectile_speed'), ('ammo', 'ammo'), ('projectile_radius', 'projectile_radius')):
            if gd.get(src):
                att[dst] = gd[src]
        for f in ('range', 'ammo', 'reload_s', 'projectile_speed', 'projectile_radius', 'spread_deg', 'bullets', 'damage', 'pierce', 'hold',
                  'always_max_range', 'duration_s'):
            if ka.get(f) is not None:
                att[f] = ka[f]
        if ka.get('kind') in ('lob', 'area', 'cone', 'melee') or not att.get('kind'):
            att['kind'], att['aim'] = ka.get('kind', att.get('kind')), ka.get('aim', att.get('aim'))   # the game's shape decides how to aim
        if gd.get('lob') or ka.get('over_walls'):
            att['over_walls'] = True
        att.setdefault('range', ranges.attack_range(name))
        att.setdefault('over_walls', brawlers.shoots_over_walls(name))
        att.setdefault('projectile_speed', DEFAULT_PROJ_SPEED)
        att.setdefault('kind', 'projectile')
        att.setdefault('ammo', 3)
        sup = dict(p.get('super') or {})
        ks = k.get('super') or {}
        if ks:
            fam = lambda kind: str(kind or '').split('_')[0]
            if fam(sup.get('kind')) != fam(ks['kind']):          # the hand notes guessed another kind: trust the game, take its use rules
                sup['use_when'], sup['avoid_when'] = ks['use_when'], ks['avoid_when']
            sup.update({f: ks[f] for f in ('kind', 'aim', 'over_walls', 'breaks_walls', 'hits_to_super', 'name', 'name_de') if ks.get(f) is not None})
            if ks.get('range'):
                sup['range'] = ks['range']
            sup.setdefault('use_when', ks['use_when'])
        if gd.get('super_range'):
            sup.setdefault('range', gd['super_range'])
        gadgets = []
        hand = {kit.norm_name(g.get('name')): g for g in p.get('gadgets') or []}
        for g in k.get('gadgets') or []:                        # both gadgets of the brawler (which one is equipped: cfg 'gadget')
            g = dict(g)
            h = hand.get(kit.norm_name(g['name']))
            if h and h.get('use_when') and g['category'] not in ('heal_self', 'heal_team', 'mobility', 'defense'):
                g['use_when'] = list(h['use_when'])              # tactical notes for damage/utility gadgets
            gadgets.append(g)
        if not gadgets:
            gadgets = p.get('gadgets') or []
        return dict(attack=att, super=sup, gadgets=gadgets, role=p.get('role'),
                    preferred=p.get('preferred_distance'), speed=gd.get('speed') or info.get('speed') or 2.6,
                    reload=ka.get('reload_s') or info.get('reload') or 1.5, hp=gd.get('hp') or info.get('hp') or 7000)

    def _update_ammo(self, now, reload_s, max_ammo):
        if self.ammo_t is not None:
            self.ammo = min(max_ammo, self.ammo + (now - self.ammo_t) / max(.3, reload_s))
        self.ammo_t = now

    # ---- decision -----------------------------------------------------------------------------
    def decide(self, tr, terrain, cfg, now, safety=None, ctx=None):
        ctx = ctx or {}
        me = tr['me']
        if self.t0 is None:
            self.t0 = now
        prof = self.profile(cfg.get('brawler'))
        att = prof['attack']
        rng = float(att.get('range') or 6.0)
        over = bool(att.get('over_walls'))
        self._update_ammo(now, prof['reload'], att.get('ammo') or 3)
        ax, ay = _norm(cfg.get('attack') or (0.0, -1.0))
        px_, py_ = -ay, ax
        # map localization (perception/maploc): real goal mouths from the game's map grid; without it: straight up = attack direction
        gv, ogv = tr.get('goal_vec'), tr.get('own_goal_vec')
        gd = math.hypot(*gv) if gv else None
        atk = _norm(gv) if gv and gd > .5 else (ax, ay)
        loc = tr.get('loc') if (tr.get('map') or {}).get('stable', True) else None
        me_map = tr.get('me_map')
        self._cam = tuple(tr.get('cam') or (0.0, 0.0))
        if self.bumps and terrain:                               # remembered obstacles -> extra wall polygons (steering checks AND A*)
            extra = []
            rx, ry = BUMP_RADIUS * TW, BUMP_RADIUS * TW * VY * FY
            for bx, by in self.bumps:
                sx, sy = (bx + self._cam[0]) / strategy.W, (by + self._cam[1]) / strategy.H
                if -.05 <= sx <= 1.05 and -.05 <= sy <= 1.05:
                    extra.append([(sx - rx, sy - ry), (sx + rx, sy - ry), (sx + rx, sy + ry), (sx - rx, sy + ry)])
            if extra:
                terrain = dict(terrain, walls=list(terrain.get('walls') or []) + extra)
        mask = self._walls(terrain)
        hp = tr.get('hp') if tr.get('hp') is not None else 1.0
        lead = ctx.get('lead') or 0

        enemies = [e for e in tr.get('enemies') or []]
        live = [e for e in enemies if not e.get('stale')]
        targets = [e for e in live if not e.get('shield')]        # spawn-protected enemies (white bubble) are invulnerable: never targets
        mates = tr.get('mates') or []
        ev = sorted(((math.hypot(*tile_vec(me, e)), tile_vec(me, e), e) for e in enemies), key=lambda x: x[0])
        evl = [x for x in ev if not x[2].get('stale')]
        evt = [x for x in evl if not x[2].get('shield')]
        mv_ = [(math.hypot(*tile_vec(me, m)), tile_vec(me, m), m) for m in mates]
        near_d = evl[0][0] if evl else 99.0
        self._now = now
        aimer = getattr(self, 'aimer', None)
        if aimer is None:
            aimer = self.aimer = aimmod.Aimer()
        aimer.set_brawler(cfg.get('brawler'))
        for _d, _v, e in evl:
            aimer.note_velocity(e.get('id'), now, _tiles_per_s(e))
        aimer.resolve(live, now)
        age = now - tr['t'] if isinstance(tr.get('t'), (int, float)) else 0.0
        latency = LATENCY_S + (age if 0.0 <= age <= .4 else 0.0)     # frame age (capture -> now) + touch delay

        # threat: enemies that can reach us soon, weighted by their health
        threat = 0.0
        for d, v, e in ev:
            reach = max(0.0, 1.0 - max(0.0, d - ENEMY_THREAT_RANGE * .6) / (ENEMY_THREAT_RANGE * .8))
            threat += reach * (.5 + .5 * (e.get('hp') if e.get('hp') is not None else 1.0)) * (.5 if e.get('stale') else 1.0)
        support = sum(1 for d, _v, _m in mv_ if d < 5.0)
        down = tr.get('down') or {}
        adv = (int(down.get('enemies') or 0) - int(down.get('mates') or 0)) if getattr(self, 'use_adv', True) else 0

        ball = tr.get('ball')
        if ball:
            self.last_ball = (now, dict(ball))
            self.last_ball_w = (now, ball['x'] * strategy.W - self._cam[0], ball['y'] * strategy.H - self._cam[1])
        elif getattr(self, 'last_ball', None) and now - self.last_ball[0] < BALL_MEMORY_S and self.plan in ('get_ball', 'carry'):
            ball = dict(self.last_ball[1], state='memory')         # ball vanished for a moment (occluded/flicker): keep the plan going
        owner = ball.get('owner') if ball else None
        bv = tile_vec(me, ball) if ball else None
        bd = math.hypot(*bv) if ball else None
        if ball and owner == 'me' and bd < 1.2:
            carry = True                                         # held by me AND at my feet (a far 'held by me' ball was a tracker mistake)
        elif ball and (ball.get('free') is True or owner in ('mate', 'enemy')):
            carry = False
        else:
            carry = bool(ball and bd < 1.5 and (not evl or near_d > bd))
        if self.plan == 'carry' and ball and bd < 1.2 and owner not in ('mate', 'enemy'):
            carry = True                                         # sticky: the ball's free/held flag flickers while dribbling (13 % of ticks)

        # ---- utilities ----------------------------------------------------------------------
        U = {}
        speed = max(1.5, prof['speed'])
        if carry:
            U['carry'] = 1.2
        if ball and not carry and owner is None:
            t_me = bd / speed
            t_mate = min((math.hypot(*tile_vec(m, ball)) / 2.7 for m in mates), default=99.0)
            t_enemy = min((math.hypot(*tile_vec(e, ball)) / 2.7 for e in live), default=99.0)
            u = .75
            if t_mate < t_me * .7:
                u *= .45                                         # a teammate gets there first: don't double up
            if t_enemy < t_me * .6 and hp < .5:
                u *= .5                                          # an enemy gets there first and we are hurt
            if ball.get('state') == 'predicted':
                u *= .8
            ball_threat = min((math.hypot(*tile_vec(e, ball)) for e in live), default=99.0)
            if hp < .35 and ball_threat < 3.0:
                u *= .5                                          # low on health and an enemy sits next to the ball
            U['get_ball'] = u
        ball_first = U.get('get_ball', 0) >= .6
        if owner == 'mate':
            U['escort'] = .6
        if owner == 'enemy':
            U['defend'] = .85
        role = prof.get('role')
        for d, v, e in evt:
            if d > rng + (5 if role in ENGAGE_ROLES else 4):
                continue
            ehp = e.get('hp') if e.get('hp') is not None else 1.0
            u = .45 + .3 * (1 - ehp) + (.15 if d <= rng else 0) + (.1 if e.get('spawn') else 0) * -1
            u -= .35 * max(0.0, threat - 1.0) * (1 - hp)
            if role in ENGAGE_ROLES and hp > .5 and d < 7.5:
                u += .25                                         # tanks/assassins: closing in IS their job
            if d <= IMMEDIATE_THREAT and ehp > .2:
                u += .2                                          # an enemy right on top of us: deal with it before chasing the ball
            if ball_first and d > IMMEDIATE_THREAT:
                u -= .15 if role in ENGAGE_ROLES else .35        # Brawl Ball: the free ball first, unless the enemy is in our face
            if hp < .35 and ehp > .3:
                u *= .5                                          # low on health: only finish off nearly dead enemies
            u += ADV_FIGHT * max(-2, min(2, adv))                # enemies taken down: press the advantage; mates down: careful
            U[f'fight:{e.get("id", id(e))}'] = max(0.05, u)
        hp_flee = RETREAT_HP + .15 * min(1.0, max(0.0, (8000 - prof['hp']) / 4000.0)) + (.05 if lead >= 1 else 0)
        if hp < hp_flee and threat > .3:
            U['retreat'] = .8 + 2.5 * (hp_flee - hp)            # urgency grows fast as health drops (live: v2 pushed in at low HP more than v1)
        elif threat > OUTNUMBER_T + support + .5 * adv:
            U['retreat'] = .55 + .1 * (threat - OUTNUMBER_T - support - .5 * adv)
        if getattr(self, 'use_regen', True) and not carry and hp < REGEN_HP and threat < .35 and 'retreat' not in U:
            U['regen'] = .42 + .9 * (REGEN_HP - hp)              # nobody on us: back off a little and heal up before the next fight
        U['position'] = .3

        # commitment
        cur = self.plan
        if cur in U and now - self.plan_since < 2.5:
            U[cur] += COMMIT_BONUS
        best = max(U, key=U.get)
        if cur in U and cur != best and now - self.plan_since < MIN_HOLD_S and best.split(':')[0] not in URGENT_PLANS:
            best = cur
        if best != cur:
            self.plan, self.plan_since = best, now
        plan = best.split(':')[0]
        target_e = None
        if plan == 'fight':
            target_e = next((x for x in evt if f'fight:{x[2].get("id", id(x[2]))}' == best), None)

        out = dict(move=None, shoot=None, why=plan, carry=carry, dest=None, passing=False, pass_to=None, aim_mode='manual', use=[])

        # ---- movement ---------------------------------------------------------------------------
        want, dest, dodge_w = None, None, .0
        if plan == 'carry':
            want, dest = atk, (gv if gv else (ax * 6, ay * 6))   # to the goal mouth (A* around walls), not just "up"
            gpx, gpy = -atk[1], atk[0]
            ahead = [x for x in evl if x[0] < 3.5 and (x[1][0] * atk[0] + x[1][1] * atk[1]) > -.5]
            if ahead:                                            # someone in front: go around on the freer side
                side = -(ahead[0][1][0] * gpx + ahead[0][1][1] * gpy)
                s = math.copysign(1, side) if abs(side) > .3 else self.strafe
                want = (atk[0] + gpx * .9 * s, atk[1] + gpy * .9 * s)
        elif plan == 'get_ball':
            bvel = _tiles_per_s(ball) if ball else (0, 0)
            aim = intercept(bv, bvel, speed, latency=.0)          # run to where the ball will be
            want, dest = aim, aim
            dodge_w = .25 if near_d < 5 else 0
        elif plan == 'escort':
            lat = bv[0] * px_ + bv[1] * py_
            if abs(lat) > .5:
                self.sup_side = -1 if lat > 0 else 1
            fwd = _norm((gv[0] - bv[0], gv[1] - bv[1])) if gv else (ax, ay)   # ahead of the carrier, towards the goal
            tgt = (bv[0] + fwd[0] * 3.0 - fwd[1] * self.sup_side * 2.0, bv[1] + fwd[1] * 3.0 + fwd[0] * self.sup_side * 2.0)
            want, dest = tgt, tgt
            dodge_w = .3
        elif plan == 'defend':
            carrier = min(live, key=lambda e: math.hypot(*tile_vec(e, ball)), default=None)
            if carrier is not None:
                cv = tile_vec(me, carrier)
                back = _norm((ogv[0] - cv[0], ogv[1] - cv[1])) if ogv else (-ax, -ay)    # between the carrier and OUR goal
                k = min(3.0, max(1.5, rng * .35))
                blk = (cv[0] + back[0] * k, cv[1] + back[1] * k)
                want = blk if rng > 6 and math.hypot(*blk) > 1 else cv
                dest = want
                target_e = (math.hypot(*cv), cv, carrier)
            dodge_w = .35
        elif plan == 'fight' and target_e:
            d, v, e = target_e
            pref = prof['preferred'] or (max(1.2, rng * .8) if rng > 4.5 else 1.0)
            u = _norm(v)
            radial = (d - pref) / max(1.0, pref)                 # >0: too far -> close in, <0: too close -> back off
            radial = max(-1.0, min(1.0, radial * 1.5))
            want = (u[0] * radial, u[1] * radial)
            dest = v
            dodge_w = .8
            if not over and d <= rng and self.blocked(mask, me, v, d):
                want, dodge_w = v, .2                             # wall in between: walk around it (A*)
        elif plan == 'regen':
            fx = sum(x[1][0] / max(x[0], .7) ** 2 for x in ev if x[0] < 12)
            fy = sum(x[1][1] / max(x[0], .7) ** 2 for x in ev if x[0] < 12)
            home = _norm(ogv) if ogv and math.hypot(*ogv) > 3.0 else (-ax, -ay)
            away = _norm((-fx, -fy)) if math.hypot(fx, fy) > 1e-6 else home
            mate = min(mv_, key=lambda x: x[0], default=None)
            if mate and mate[0] > 2.5:                           # heal close to a teammate (cover), but not in front of them
                mu = _norm(mate[1])
                away = (away[0] + .6 * mu[0], away[1] + .6 * mu[1])
            nearest = evl[0][0] if evl else 99.0
            want = (away[0] + .4 * home[0], away[1] + .4 * home[1]) if nearest < 9.0 else None   # far enough: just stand (no wasted moves)
            dodge_w = .2
        elif plan == 'retreat':
            fx = sum(x[1][0] / max(x[0], .7) ** 2 for x in ev if x[0] < 9)
            fy = sum(x[1][1] / max(x[0], .7) ** 2 for x in ev if x[0] < 9)
            away = _norm((-fx, -fy)) if math.hypot(fx, fy) > 1e-6 else (-ax, -ay)
            mate = min(mv_, key=lambda x: x[0], default=None)
            thr = _norm(evl[0][1]) if evl else (0.0, 0.0)
            if mate and mate[0] > 1.5:
                mu = _norm(mate[1])
                if mu[0] * thr[0] + mu[1] * thr[1] < .3:         # only towards a teammate who is NOT behind the enemy (live: retreat walked into enemies)
                    away = (away[0] + .7 * mu[0], away[1] + .7 * mu[1])
            home = _norm(ogv) if ogv and math.hypot(*ogv) > 2.0 else (-ax, -ay)
            want = (away[0] + home[0] * strategy.GOAL_PULL_RETREAT, away[1] + home[1] * strategy.GOAL_PULL_RETREAT)
            dodge_w = .3
        else:                                                    # position: go where the play is - never blindly into the enemy goal
            t = now - self.t0
            lb = getattr(self, 'last_ball_w', None)
            if ball:
                want, dest = bv, bv
            elif lb and now - lb[0] < LAST_BALL_S:               # last known ball position (world coordinates)
                lv = tile_vec(me, dict(x=(lb[1] + self._cam[0]) / strategy.W, y=(lb[2] + self._cam[1]) / strategy.H))
                want, dest = (lv, lv) if math.hypot(*lv) > 1.5 else ((px_ * math.sin(t / 2.2), py_ * math.sin(t / 2.2)), None)
            elif evt and (role in ENGAGE_ROLES or adv >= 1) and hp > .5:     # tank/assassin, or we outnumber them: go to the nearest enemy
                want, dest = evt[0][1], evt[0][1]
            elif adv <= -1 and ogv and math.hypot(*ogv) > 6.0:   # outnumbered: fall back towards our goal and wait for the team
                want, dest = ogv, ogv
            elif mv_:                                            # stay with the team, slightly ahead of the nearest teammate
                d, v, _m = min(mv_, key=lambda x: x[0])
                tgt = (v[0] + ax * 1.5, v[1] + ay * 1.5)
                want, dest = (tgt, tgt) if math.hypot(*tgt) > 1.2 else ((px_ * math.sin(t / 2.2), py_ * math.sin(t / 2.2)), None)
            else:
                want = (ax * .25 + px_ * math.sin(t / 2.2), ay * .25 + py_ * math.sin(t / 2.2))
            dodge_w = .3

        # dodge/strafe: perpendicular to the strongest threat, flipping at random intervals (looks human, is harder to hit)
        if now >= self.strafe_until:
            self.strafe = -self.strafe
            self.strafe_until = now + random.uniform(*STRAFE_PERIOD)
        if want is not None and dodge_w > 0 and evl and evl[0][0] < ENEMY_THREAT_RANGE + 1:
            tv = _norm(evl[0][1])
            perp = (-tv[1] * self.strafe, tv[0] * self.strafe)
            if mask is not None and not self._free(mask, me, math.atan2(perp[1], perp[0]), 1.5):
                self.strafe = -self.strafe
                perp = (-perp[0], -perp[1])
            w = _norm(want) if math.hypot(*want) > 1e-6 else (0.0, 0.0)
            want = (w[0] + perp[0] * dodge_w, w[1] + perp[1] * dodge_w)
        # spacing: don't stack on a teammate
        if want is not None:
            for d, v, _m in mv_:
                if d < 1.4 and plan not in ('carry',):
                    u = _norm(v)
                    want = (want[0] - u[0] * .4, want[1] - u[1] * .4)

        # ---- attack -------------------------------------------------------------------------------
        if carry:
            want = self._carry_decision(out, me, mask, evl, mv_, atk[0], atk[1], hp, rng, over, want, gv=gv, loc=loc, me_map=me_map)
        else:
            tgt = target_e or (evt[0] if evt else None)
            if tgt and tgt[0] <= rng * .97 and (over or not self.blocked(mask, me, tgt[1], tgt[0])):
                d, v, e = tgt
                ehp = e.get('hp') if e.get('hp') is not None else 1.0
                worth = self.ammo >= 1.3 or d < rng * .85 or ehp < .5 or plan in ('defend', 'retreat', 'fight')   # sim: v3 fired 15 % less than v1 and lost fights
                if plan == 'regen' and d > IMMEDIATE_THREAT and ehp > .3:
                    worth = False                                # attacking restarts the 3 s regen timer: only for a kill or self-defence
                if self.ammo >= 1.0 and worth:
                    kind = att.get('kind')
                    if kind in ('melee', 'cone', 'area', 'beam') or att.get('aim') == 'auto':
                        out['shoot'], out['aim_mode'] = v, 'auto'
                    elif getattr(self, 'use_aim', True):
                        lob = bool(att.get('over_walls') or kind == 'lob' or att.get('aim') == 'lob')
                        sol = aimer.solve(v, _tiles_per_s(e), float(att.get('projectile_speed') or DEFAULT_PROJ_SPEED), latency, tid=e.get('id'),
                                          now=now, proj_r=att.get('projectile_radius'), kind='lob' if lob else 'projectile',
                                          spread_deg=float(att.get('spread_deg') or 0), bullets=int(att.get('bullets') or 1),
                                          area_r=att.get('area_radius'))
                        thr = aimmod.fire_threshold(self.ammo, float(att.get('ammo') or 3), ehp, d, plan)
                        out['aim_p'], out['aim_thr'] = round(sol['p'], 2), round(thr, 2)
                        reach = math.hypot(*sol['aim']) <= rng * 1.03
                        if sol['p'] >= thr and (reach or d < rng * .75):
                            out['shoot'] = sol['aim']
                            self._last_sol = (sol, e.get('id'), ehp)
                            if lob:
                                # throwers: the drag length IS the throw distance (live: they always threw at full range)
                                out['shoot_frac'] = max(.22, min(1.0, math.hypot(*sol['aim']) / max(rng, .5)))
                                out['shoot_hold'] = .3
                    else:
                        aim_ = intercept(v, _tiles_per_s(e), float(att.get('projectile_speed') or DEFAULT_PROJ_SPEED))
                        out['shoot'] = aim_
                        if att.get('over_walls') or att.get('kind') == 'lob' or att.get('aim') == 'lob':
                            out['shoot_frac'] = max(.22, min(1.0, math.hypot(*aim_) / max(rng, .5)))
                            out['shoot_hold'] = .3
                    out['target_id'] = e.get('id')
        out['blocked'] = False

        # ---- abilities (profiles) -----------------------------------------------------------------
        self._gadget_pick = cfg.get('gadget')
        self._threat = threat
        out['use'] = self._abilities(prof, now, hp, ev, evl, mv_, plan, carry, owner, me)
        out['ability'] = bool(out['use'])                         # compatibility with bot._use_abilities
        out['hurt'] = hp < hp_flee
        out['near_d'] = near_d

        # ---- steer, escape, turn limit ------------------------------------------------------------
        if now < self.escape_until and self.escape_dir is not None:
            want, dest, out['why'] = self.escape_dir, None, 'befreien'
        if want is not None and math.hypot(*want) > 1e-3:
            out['move'] = self.steer(mask, me, want, dest, terrain, now)
        out['dest'] = dest
        if out['move'] is not None:
            out['move'] = self._limit_turn(out['move'], now, out['why'])
        out['ctx'] = dict(ver=VERSION, plan=best, U={k: round(v, 2) for k, v in sorted(U.items(), key=lambda kv: -kv[1])[:5]}, hp=round(hp, 2),
                          threat=round(threat, 2), support=support, rng=rng, ammo=round(self.ammo, 1), near=round(near_d, 1),
                          ball=None if bd is None else round(bd, 1), ball_owner=owner, carry=carry, lead=lead, hp_flee=round(hp_flee, 2),
                          bumps=len(self.bumps), adv=adv, aim_p=out.get('aim_p'), kappa=round(aimer.kappa, 2))
        return out

    # ---- ball carrier: pass, kick (into a free lane), or keep carrying ---------------------------------
    def _free_len(self, mask, me, ang, max_len, loc=None, me_map=None):
        """How far (tiles) the ball can roll from me in direction ang before a wall. With map localization: the real map grid (also off
        screen, invisible border walls included, ball width checked); else the screen-visible wall mask."""
        if loc is not None and me_map is not None:
            return loc.ray_free(me_map[0], me_map[1], math.cos(ang), math.sin(ang), max_len, radius=BALL_HALF_W)
        if mask is None:
            return max_len
        mh, mw = mask.shape[:2]
        s_ = .6
        while s_ <= max_len:
            fx, fy = strategy._ahead(me, math.cos(ang), math.sin(ang), s_)
            if not (0.0 <= fx < 1.0 and 0.0 <= fy < 1.0):
                return s_                                    # leaves the screen: unknown beyond, count as free up to here
            if mask[min(mh - 1, int(fy * mh)), min(mw - 1, int(fx * mw))]:
                return max(0.0, s_ - .4)
            s_ += .4
        return max_len

    @staticmethod
    def _lane_risk(evl, u, L):
        risk, enemy_first = 0, False
        for d, v, e in evl:
            t = max(0.0, min(L, v[0] * u[0] + v[1] * u[1]))
            if t > .5 and math.hypot(v[0] - u[0] * t, v[1] - u[1] * t) < 1.3:
                risk += 1
            if math.hypot(u[0] * L - v[0], u[1] * L - v[1]) < .6 * L:
                enemy_first = True
        return risk, enemy_first

    def kick_lanes(self, me, mask, evl, ax, ay, gv=None, loc=None, me_map=None):
        """Score kick directions around the attack direction: forward progress, free length (the kick cannot pass walls; live it was
        kicked straight into walls), enemies close to the lane (interception), who reaches the landing spot first.
        With map localization every direction is simulated on the real grid INCLUDING bounces (the ball bounces off walls): progress =
        how much closer to the goal mouth the ball comes to rest - a kick into a wall that bounces back scores negative."""
        lanes = []
        base = math.atan2(ay, ax)
        gd = math.hypot(*gv) if gv else None
        use_map = loc is not None and me_map is not None and gv is not None
        eg = (me_map[0] + gv[0], me_map[1] + gv[1]) if use_map else None
        for deg in (0, 15, -15, 30, -30, 45, -45, 60, -60, 80, -80):
            a = base + math.radians(deg)
            u = (math.cos(a), math.sin(a))
            if use_map:
                kp = loc.kick_path(me_map[0], me_map[1], u[0], u[1])
                if kp['own_goal']:
                    continue
                end = (kp['end'][0] - me_map[0], kp['end'][1] - me_map[1])          # landing spot relative to me
                L = math.hypot(*end)
                if L < 2.0:
                    continue
                progress = gd - math.hypot(eg[0] - kp['end'][0], eg[1] - kp['end'][1]) + (6.0 if kp['goal'] else 0.0)
                risk, enemy_first = self._lane_risk(evl, u, min(L, kp['dist']) if not kp['bounces'] else 2.0)
                if any(math.hypot(end[0] - v[0], end[1] - v[1]) < .6 * L for _d, v, _e in evl):
                    enemy_first = True
                aim = end if not kp['bounces'] else (u[0] * KICK_RANGE, u[1] * KICK_RANGE)
            else:
                L = self._free_len(mask, me, a, KICK_RANGE)
                if L < 2.0:
                    continue
                risk, enemy_first = self._lane_risk(evl, u, L)
                progress = (u[0] * ax + u[1] * ay) * L
                aim = (u[0] * L, u[1] * L)
            score = progress + .25 * L - 2.5 * risk - (2.0 if enemy_first else 0.0)
            lanes.append(dict(score=score, u=u, L=L, risk=risk, enemy_first=enemy_first, deg=deg, progress=progress, aim=aim))
        return sorted(lanes, key=lambda l: -l['score'])

    def goal_shots(self, evl, gv, loc, me_map, step_deg=4):
        """Kicks that end in the goal (map localization needed): every direction is simulated on the grid with bounces (bank shots
        count). Directions are grouped into runs of neighbouring scoring angles; the middle of a wide run forgives aim error.
        -> list best first: fewest enemies on the path, widest run, shortest path."""
        if not (gv and loc is not None and me_map is not None):
            return []
        if math.hypot(*gv) > KICK_RANGE + 4.0:                  # far away: no kick can reach (saves the simulation)
            return []
        hits = []
        for deg in range(0, 360, step_deg):
            a = math.radians(deg)
            kp = loc.kick_path(me_map[0], me_map[1], math.cos(a), math.sin(a))
            hits.append(kp if kp['goal'] else None)
        n = len(hits)
        runs, i = [], 0
        start = next((k for k in range(n) if hits[k] is None), None)
        if start is None:
            runs = [list(range(n))]
        else:
            cur = []
            for k in range(start, start + n):
                j = k % n
                if hits[j] is not None:
                    cur.append(j)
                elif cur:
                    runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
        out = []
        for run in runs:
            mid = run[len(run) // 2]
            kp = hits[mid]
            a = math.radians(mid * step_deg)
            u = (math.cos(a), math.sin(a))
            first = (kp['pts'][1][0] - me_map[0], kp['pts'][1][1] - me_map[1]) if len(kp['pts']) > 1 else u
            seg = min(kp['dist'], 3.0) if kp['bounces'] else kp['dist']   # bank shot: only the first leg is checked for blockers
            risk, _ef = self._lane_risk(evl, u, seg)
            out.append(dict(u=u, L=kp['dist'], risk=risk, width=len(run) * step_deg, bounces=kp['bounces'], first=first))
        return sorted(out, key=lambda g: (g['risk'], g['bounces'] > 0, -min(g['width'], 16), g['L']))

    def _carry_decision(self, out, me, mask, evl, mv_, ax, ay, hp, rng, over, want, gv=None, loc=None, me_map=None):
        prange = min(rng, strategy.PASS_MAX) * .95
        close = [x for x in evl if x[0] < 3.5]
        pressure = bool(close)
        shots = self.goal_shots(evl, gv, loc, me_map)
        out['goal_shots'] = [(round(math.degrees(math.atan2(g['u'][1], g['u'][0]))), g['width'], g['risk'], g['bounces']) for g in shots[:3]]
        if shots and (shots[0]['risk'] == 0 or (pressure and shots[0]['L'] < 4.0)) and (shots[0]['width'] >= 8 or shots[0]['L'] < 3.0):
            g = shots[0]                                     # the simulated kick ends in the goal (bank shots included): shoot
            out['shoot'] = (g['u'][0] * KICK_RANGE, g['u'][1] * KICK_RANGE)
            out['why'] = 'shoot_goal'
            return want
        passes = []
        for d, v, m in mv_:
            back = max(0.0, -(v[0] * ax + v[1] * ay))
            if strategy.PASS_MIN <= d <= prange and back <= strategy.PASS_BACK_MAX and (over or not self.blocked(mask, me, v, d)):
                open_ = min((math.hypot(v[0] - x[1][0], v[1] - x[1][1]) for x in evl), default=99.0)   # nearest enemy to the receiver
                if open_ > 2.0:
                    passes.append((d + 2.0 * back - .5 * min(open_, 6.0), v, m))
        lanes = self.kick_lanes(me, mask, evl, ax, ay, gv, loc, me_map)
        best = lanes[0] if lanes else None
        out['kick_lanes'] = [(l['deg'], round(l['L'], 1), round(l['score'], 1)) for l in lanes[:4]]
        if pressure:
            if passes:                                       # under pressure: pass to an open teammate
                _sc, v, m = min(passes, key=lambda p: p[0])
                out['shoot'], out['passing'], out['pass_to'] = v, True, (round(m['x'], 3), round(m['y'], 3))
                out['why'] = 'pass'
            elif best is not None:
                # nobody open: kick the ball far into the best free lane - the enemies must chase it, and our hands are free to fight
                far = max(lanes[:4], key=lambda l: l['score'] + .3 * l['L'])
                out['shoot'] = far['aim']
                out['why'] = 'clear'
            if hp < .35 and close:                           # low on health: back off after getting rid of the ball
                fx = sum(x[1][0] / max(x[0], .7) ** 2 for x in close)
                fy = sum(x[1][1] / max(x[0], .7) ** 2 for x in close)
                want = _norm((-fx, -fy)) if math.hypot(fx, fy) > 1e-6 else want
        elif best is not None and best['L'] >= 6.0 and best['progress'] >= 4.0 and not best['risk'] and not best['enemy_first']:
            out['shoot'] = best['aim']                       # long free lane ahead: kick (the ball is faster than running)
            out['why'] = 'kick'
        else:
            out['why'] = 'carry'                             # no safe lane: keep the ball and dribble around enemies
        return want

    def start_escape(self, now, intended, mask=None, me=None, duration=1.2):
        """Stuck: remember an invisible obstacle ~0.8 tiles ahead in the pushed direction (world coordinates), then escape."""
        if me is not None and intended and math.hypot(*intended) > 1e-6:
            u = _norm(intended)
            fx, fy = me['x'] + u[0] * .8 * TW, me['y'] + u[1] * .8 * TW * VY * FY
            self.bumps = (self.bumps + [(fx * strategy.W - self._cam[0], fy * strategy.H - self._cam[1])])[-BUMP_MAX:]
        return super().start_escape(now, intended, mask, me, duration)

    def note_shot(self):
        """bot.py calls this when a shot was really sent (ammo model; the aimer checks it against the target's health bar later)."""
        self.ammo = max(0.0, self.ammo - 1.0)
        if self._last_sol is not None and getattr(self, 'aimer', None) is not None:
            sol, tid, hp = self._last_sol
            self.aimer.register_shot(sol, tid, hp, self._now)
            self._last_sol = None

    def aim_stats(self):
        a = getattr(self, 'aimer', None)
        if a is None:
            return None
        return dict(shots=a.stats['shots'], checked=a.stats['resolved_total'], hits=a.stats['hits_total'], kappa=round(a.kappa, 2))

    # ---- abilities ----------------------------------------------------------------------------------
    def _abilities(self, prof, now, hp, ev, evl, mv_, plan, carry, owner, me):
        out = []
        cond = dict(
            enemy_in_range=bool(evl and evl[0][0] <= (prof['super'].get('range') or prof['attack']['range'])),
            enemy_close=bool(evl and evl[0][0] < 3.0),
            enemy_low_hp=any((e.get('hp') or 1) < .4 and d < prof['attack']['range'] for d, _v, e in evl),
            multiple_enemies=sum(1 for d, _v, _e in evl if d < 6) >= 2,
            self_low_hp=hp < .45,
            mates_hurt=False,                                     # teammates' HP is not read yet
            mates_near=any(d < 4 for d, _v, _m in mv_),
            mates_near_fight=any(d < 4 for d, _v, _m in mv_) and bool(evl and evl[0][0] < 7.0),
            under_fire=bool(evl and (evl[0][0] < 3.0 or (hp < .6 and evl[0][0] <= max(prof['attack']['range'], 5.0) and getattr(self, '_threat', 0) > .5))),
            engage=plan in ('fight', 'defend') and hp > .5,
            escape=plan == 'retreat',
            defend_goal=plan == 'defend',
            carry_ball=carry,
            clear_bush=False, break_walls=False,
            always_when_ready=True)
        evt = [x for x in evl if not x[2].get('shield')]
        target = evt[0] if evt else None

        def aim_for(kind, aimtype):
            if aimtype in ('self', 'auto') or kind in ('heal_team', 'heal_self', 'shield', 'buff', 'mode_switch', 'defense'):
                return None
            if kind in ('dash_escape', 'teleport', 'mobility', 'dash_engage') and plan == 'retreat' and target:
                v = target[1]
                return (-v[0], -v[1])
            if target:
                if getattr(self, 'use_aim', True) and getattr(self, 'aimer', None) is not None:
                    return self.aimer.solve(target[1], _tiles_per_s(target[2]), float(prof['attack'].get('projectile_speed') or DEFAULT_PROJ_SPEED),
                                            LATENCY_S, tid=target[2].get('id'), now=self._now)['aim']
                return intercept(target[1], _tiles_per_s(target[2]), float(prof['attack'].get('projectile_speed') or DEFAULT_PROJ_SPEED))
            return None

        sup = prof['super']
        if sup:
            use = [c for c in sup.get('use_when') or ['enemy_in_range'] if cond.get(c)]
            avoid = [c for c in sup.get('avoid_when') or [] if cond.get(c)]
            if use and not avoid and now - self.last_use.get('super', -1e9) > 1.5:
                aim = aim_for(sup.get('kind'), sup.get('aim'))
                u_ = dict(button='super', aim=aim, why=use[0])
                if aim is not None and (sup.get('aim') == 'thrown' or sup.get('kind') in ('damage_thrown', 'dash_engage', 'dash_escape', 'teleport', 'area_control')):
                    srng = float(sup.get('range') or prof['attack']['range'] or 6.0)
                    u_['frac'] = max(.22, min(1.0, math.hypot(*aim) / max(srng, .5)))   # thrown supers / jumps land where the drag says
                    u_['hold'] = .3
                out.append(u_)
        elif cond['enemy_in_range'] and (cond['enemy_low_hp'] or cond['multiple_enemies'] or cond['engage']):
            out.append(dict(button='super', aim=None, why='default'))
        g = self._equipped_gadget(prof['gadgets'])
        gap = max(4.0, float(g.get('cooldown_s') or 4.0) * .95) if g else 4.0     # real cooldown from the game files
        if now - self.last_use.get('gadget', -1e9) > gap:
            if g:                                                 # equipped gadget known (cfg 'gadget'): its own conditions
                use = [c for c in g.get('use_when') or [] if cond.get(c)]
                if use:
                    out.append(dict(button='gadget', aim=aim_for(g.get('category') or g.get('kind'), g.get('aim')), why=f"{g.get('name')}:{use[0]}"))
            elif prof['gadgets']:
                # equipped gadget unknown: a moment where any of the two helps - in a real fight (enemy in range, engaging or under fire);
                # aim at the target if either is aimed (a drag on a non-aimed gadget just activates it)
                if cond['enemy_in_range'] and (cond['engage'] or cond['under_fire']):
                    aimed = any(x.get('aim') == 'aimed' for x in prof['gadgets'])
                    out.append(dict(button='gadget', aim=aim_for('damage', 'aimed') if aimed else None, why='unknown_gadget'))
            elif cond['self_low_hp'] and cond['enemy_close'] or cond['engage'] and cond['enemy_close']:
                out.append(dict(button='gadget', aim=None, why='default'))
        if any(u['button'] == 'super' for u in out) and (cond['engage'] or cond['multiple_enemies']):
            out.insert(0, dict(button='hyper', aim=None, why='with_super'))
        return out

    @staticmethod
    def _equipped_gadget_from(gadgets, pick):
        if not gadgets or pick in (None, '', 0, '0'):
            return None
        if str(pick).isdigit():
            i = int(pick) - 1
            return gadgets[i] if 0 <= i < len(gadgets) else None
        n = kit.norm_name(pick)
        return next((g for g in gadgets if n and n in (kit.norm_name(g.get('name')), kit.norm_name(g.get('name_de')))), None)

    def _equipped_gadget(self, gadgets):
        return self._equipped_gadget_from(gadgets, getattr(self, '_gadget_pick', None))

    def note_use(self, button, now):
        self.last_use[button] = now
