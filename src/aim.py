"""Aiming: where to shoot (lead) and whether a shot is worth it (hit chance), fitted on real enemy movement from the recordings.

Measured on 7,995 real shot situations (logs/replays, enemies' tracked motion, a 12 tiles/s projectile, the bot's own position):
  - no lead (= tapping, the game's auto-aim):      34 % hits (far 22 %)
  - full straight-line lead:                       42 %
  - 70 % of the straight-line lead (LEAD_K):       44 % (close 56 %, far 34 %) - players turn, stop and juke, full lead overshoots
  - whether a shot hits depends mostly on how far the target moves SIDEWAYS during the flight and whether it just changed direction:
    68 % (steady, little sideways motion) .. 22 % (juking sideways). Sideways miss model (half-normal, maximum likelihood):
        sigma = SIGMA0 + SIGMA_DV * direction_change * flight_time + SIGMA_LAT * sideways_motion   (tiles)
    hit chance = erf(R / (sigma * sqrt 2)), R = projectile radius + target radius; calibrated (predicted .5-.6 -> 67 % real hits).
  - firing only above a hit chance of .35 keeps 61 % of the chances and raises the hit rate from 44 % to 51 % (.45: 58 %).

The planner fires when the hit chance clears a threshold that depends on ammo (full ammo: shoot more, last bullet: only good chances),
always fires point-blank or at nearly dead enemies, and learns online: every manual shot is checked against the target's health bar at
the expected arrival time; a running comparison of real vs predicted hits scales the miss model (logs/aim_calib.json, per brawler)."""
import collections
import json
import math
from pathlib import Path

LEAD_K = .7                       # share of the straight-line lead (fitted: .7 best of 0 / .5 / .7 / 1 and decay models)
SIGMA0, SIGMA_DV, SIGMA_LAT = .675, .10, .30
TARGET_R = .4                     # enemy brawler collision radius (tiles; brawlers ~120 game units, enemy brawler unknown)
DEFAULT_PROJ_R = .17
HIT_DROP = .05                    # health bar must drop at least this much around the arrival time to count a hit
CALIB = Path(__file__).resolve().parent.parent / 'logs' / 'aim_calib.json'
HIST_S = .45


def _erf(x):
    return math.erf(x)


class Aimer:
    def __init__(self):
        self.vhist = collections.defaultdict(collections.deque)   # target id -> (t, vx, vy) tiles/s
        self.pending = []                                          # shots waiting for their arrival time
        self.resolved = collections.deque(maxlen=40)              # (predicted p, hit 0/1)
        self.kappa = 1.0                                           # learned scale of the miss model (> 1: we miss more than predicted)
        self.brawler = None
        self.stats = collections.Counter()

    # ---- calibration persistence ------------------------------------------------------------
    def set_brawler(self, name):
        if name == self.brawler:
            return
        self.save()
        self.brawler = name
        self.kappa = 1.0
        try:
            d = json.loads(CALIB.read_text())
            self.kappa = float((d.get(str(name)) or {}).get('kappa', 1.0))
        except (OSError, ValueError, TypeError):
            pass

    def save(self):
        if not self.brawler or not self.stats.get('resolved'):
            return
        try:
            d = json.loads(CALIB.read_text()) if CALIB.exists() else {}
            e = d.get(str(self.brawler)) or {}
            e.update(kappa=round(self.kappa, 3), shots=int(e.get('shots', 0)) + self.stats['resolved'],
                     hits=int(e.get('hits', 0)) + self.stats['hits'])
            d[str(self.brawler)] = e
            CALIB.parent.mkdir(parents=True, exist_ok=True)
            CALIB.write_text(json.dumps(d, indent=1))
        except (OSError, ValueError):
            pass
        self.stats['resolved'] = self.stats['hits'] = 0

    # ---- motion ------------------------------------------------------------------------------
    def note_velocity(self, tid, now, v):
        if tid is None:
            return
        h = self.vhist[tid]
        h.append((now, v[0], v[1]))
        while h and now - h[0][0] > HIST_S:
            h.popleft()

    def direction_change(self, tid, now, v):
        """|v_now - v ~0.3 s ago| (tiles/s): how much the target just changed its movement (None = unknown)."""
        h = self.vhist.get(tid)
        if not h:
            return None
        old = next((x for x in h if now - x[0] >= .25), None)
        if old is None:
            return None
        return math.hypot(v[0] - old[1], v[1] - old[2])

    # ---- the shot --------------------------------------------------------------------------
    def solve(self, p, v, speed, latency, tid=None, now=0.0, proj_r=None, kind='projectile', spread_deg=0.0, bullets=1, area_r=None):
        """p: target vector from me (tiles), v: target velocity (tiles/s), speed: projectile speed (tiles/s, None = instant).
        -> dict(aim, t, p, sigma, lat, dv). The aim point leads LEAD_K of the straight-line motion over latency + flight time."""
        speed = float(speed or 0)
        t = latency + (math.hypot(*p) / speed if speed > 0 else 0.0)
        aim = p
        for _ in range(4):
            aim = (p[0] + v[0] * LEAD_K * t, p[1] + v[1] * LEAD_K * t)
            t = latency + (math.hypot(*aim) / speed if speed > 0 else 0.0)
        d = math.hypot(*p) or 1e-6
        u = (p[0] / d, p[1] / d)
        lat = abs(-u[1] * v[0] + u[0] * v[1]) * t                   # sideways distance covered during latency + flight
        dv = self.direction_change(tid, now, v)
        sigma = (SIGMA0 + SIGMA_DV * (2.0 if dv is None else dv) * t + SIGMA_LAT * lat) * self.kappa
        r = (proj_r or DEFAULT_PROJ_R) + TARGET_R
        if kind == 'lob' and area_r:
            r = max(r, area_r + TARGET_R * .5)
        if bullets > 1 and spread_deg:
            fan = 2 * d * math.tan(math.radians(min(spread_deg, 170) / 2))  # width of the fan at the target
            r += .5 * min(fan, bullets * 2 * (proj_r or DEFAULT_PROJ_R) + TARGET_R)
        if kind == 'lob':                                           # lands at the aimed point: 2-D miss (Rayleigh)
            prob = 1 - math.exp(-r * r / (2 * sigma * sigma))
        else:
            prob = _erf(r / (sigma * math.sqrt(2)))
        return dict(aim=aim, t=t, p=prob, sigma=sigma, lat=lat, dv=dv, r=r)

    # ---- learning from the health bars ---------------------------------------------------------
    def register_shot(self, sol, tid, hp, now):
        if tid is None or hp is None or sol is None:
            return
        self.pending.append(dict(tid=tid, hp=hp, eta=now + sol['t'], p=sol['p']))
        self.pending = self.pending[-12:]
        self.stats['shots'] += 1

    def resolve(self, enemies, now):
        """Check pending shots against the targets' health bars after their arrival time; adapt kappa."""
        if not self.pending:
            return
        by_id = {e.get('id'): e for e in enemies or [] if not e.get('stale')}
        keep = []
        for s in self.pending:
            if now < s['eta'] + .15:
                keep.append(s)
                continue
            e = by_id.get(s['tid'])
            if e is None or e.get('hp') is None:
                if now - s['eta'] < .8:
                    keep.append(s)                                  # not visible this frame: wait a little
                continue
            hit = (s['hp'] - e['hp']) >= HIT_DROP
            self.resolved.append((s['p'], 1 if hit else 0))
            self.stats['resolved'] += 1
            self.stats['hits'] += int(hit)
            self.stats['resolved_total'] += 1
            self.stats['hits_total'] += int(hit)
            self._adapt()
        self.pending = keep

    def _adapt(self):
        if len(self.resolved) < 12:
            return
        pred = sum(p for p, _h in self.resolved) / len(self.resolved)
        real = sum(h for _p, h in self.resolved) / len(self.resolved)
        if real < pred - .08:
            self.kappa = min(1.8, self.kappa * 1.03)                # we miss more than predicted: be more selective
        elif real > pred + .08:
            self.kappa = max(.6, self.kappa * .97)

    def summary(self):
        n = self.stats.get('resolved_total', 0)
        return dict(shots=self.stats['shots'], kappa=round(self.kappa, 2))


def fire_threshold(ammo, max_ammo, target_hp, dist, plan):
    """Minimum hit chance to pull the trigger. Full ammo: reloading is wasted anyway -> shoot more freely; last bullet: only good chances.
    Point blank or a nearly dead target: always. Defending against the ball carrier: a bit more freely."""
    if dist < 2.5:
        return 0.0
    full = ammo >= max_ammo - .4
    thr = .26 if full else .36 if ammo >= 1.6 else .46
    if target_hp is not None and target_hp < .35:
        thr -= .1
    if plan in ('defend',):
        thr -= .05
    return max(0.0, thr)
