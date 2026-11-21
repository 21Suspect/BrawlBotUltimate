"""Brawl-Ball-Taktik ohne KI: aus Figuren, Ball, Mauern und Reichweite wird pro Takt eine Entscheidung (Laufrichtung, Schuss, Fähigkeiten).

Alle Richtungen sind Kachelvektoren (tx nach rechts, ty nach unten) auf der Bodenebene; die schräge Kamera staucht
senkrechte Strecken um TILE_VY (scene.py). Brawl-Ball-Karte ist immer gleich: gegnerisches Tor oben, eigenes Tor unten
-> Angriffsrichtung = Bildschirm oben (0, -1), eigenes Tor in Richtung (0, +1); per Konfiguration 'attack' = [ax, ay] änderbar.

Reihenfolge der Entscheidungen: Flucht > Ball führen > Ball vom Gegner zurückholen (verteidigen) > Ballträger im Team begleiten
> Ball holen > Gegner bekämpfen > zuletzt Gesehenes > suchen. Ist die Luftlinie zum Ziel durch eine Mauer blockiert, läuft der
Spieler den A*-Weg (pathing.route); nur wenn auch der fehlt, wird die Richtung seitlich gedreht."""
import math
import cv2
import numpy as np

import brawlers
import camera
import pathing
import ranges
import scene

W, H = 1448.0, 664.0
TW, VY = scene.TILE_W, scene.TILE_VY
FY = W / H                                   # Bruchteil der Höhe pro Bruchteil der Breite
MASK = (290, 133)
PASS_MIN, PASS_MAX, PASS_BACK_MAX = 1.2, 8.0, 3.0
TURN_RATE = math.radians(240)           # größte Drehung der Laufrichtung je Sekunde in nicht dringenden Aktionen (verhindert Hin und Her)
GOAL_PULL_FLEE, GOAL_PULL_RETREAT = .25, .2     # Zug Richtung eigenes Tor bei Flucht/Rückzug (früher .6/.5: Spieler landete im eigenen Tor und hing dort fest)
URGENT = ('flucht', 'rückzug', 'befreien', 'ball -> tor')           # hier gilt sofort die neue Richtung           # Passweite in Kacheln: näher ist zwecklos (Mitspieler steht schon am Ball), weiter trifft kaum


def tile_vec(a, b):
    """Kachelvektor von Figur a nach b auf dem Boden. Seit Nov 2026 über das Kameramodell (camera.py: Perspektive, aus den echten
    Kartenrastern gemessen) statt fester Konstanten – oben auf dem Bild sind Kacheln kleiner, die Entfernung wurde dort unterschätzt."""
    return camera.tile_vec(a, b)


def _ahead(me, ux, uy, s):
    """Bildposition (Bruchteile) s Kacheln von me in Bodenrichtung (ux, uy)."""
    return camera.offset(me, ux * s, uy * s)


class Strategy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t0 = None
        self.dodge = 1.0
        self.last_dodge = 0.0
        self.mem = None                      # (t, tx, ty) zuletzt gesehener Ball/Gegner
        self.side = 0                        # bevorzugte Ausweichseite um Hindernisse
        self.sup_side = 1                    # Seite, auf der der Spieler den Ballträger begleitet
        self._mask_key = None
        self._mask = None
        self._route = None                   # (t, Ziel, Richtung) des letzten A*-Wegs
        self.prev_dir, self.prev_t = None, 0.0           # letzte Laufrichtung (Winkel) für die Drehgeschwindigkeits-Begrenzung
        self.prev_why = None                             # Aktion des vorigen Takts: das Drehlimit gilt nur beim Wechsel zwischen Aktionen
        self.hold_mode, self.hold_until = None, 0.0     # Flucht/Rückzug wenigstens kurz durchhalten (kein Hin und Her zwischen Aktionen)
        self.escape_until = 0.0              # bis wann ein Ausweichmanöver läuft (Festhängen an Hindernissen)
        self.escape_dir = None
        self.escapes = 0

    # ---- Hindernisse ------------------------------------------------------------------------
    def _walls(self, terrain):
        if not terrain:
            return None
        key = terrain                                   # the object itself (not id(): a recycled id could return a stale mask)
        if key is not self._mask_key:
            m = np.zeros((MASK[1], MASK[0]), np.uint8)
            for poly in terrain.get('walls', []):
                pts = np.array([[p[0] * MASK[0], p[1] * MASK[1]] for p in poly], np.int32)
                cv2.fillPoly(m, [pts], 255)
            for d in terrain.get('drums', []):
                cv2.ellipse(m, (int(d['x'] * MASK[0]), int(d['y'] * MASK[1])),
                            (max(1, int(d['rx'] * MASK[0])), max(1, int(d['ry'] * MASK[1]))), 0, 0, 360, 255, -1)
            self._mask = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=1)
            self._mask_key = key
        return self._mask

    def _free(self, mask, me, ang, length=2.6):
        if mask is None:
            return True
        for s in np.arange(.8, length + .01, .4):
            fx, fy = _ahead(me, math.cos(ang), math.sin(ang), s)
            if not (0.02 < fx < .98 and 0.02 < fy < .98):
                return False
            if mask[min(MASK[1] - 1, int(fy * MASK[1])), min(MASK[0] - 1, int(fx * MASK[0]))]:
                return False
        return True

    def blocked(self, mask, me, v, d):
        """Liegt eine Mauer zwischen Spieler und Ziel (Kachelvektor v, Abstand d)? Die letzten ~0,8 Kacheln vor dem Ziel zählen nicht
        (Gegner stehen oft dicht an der Mauer), Strecken außerhalb des Bildes auch nicht."""
        if mask is None or d < 1.4:
            return False
        ux, uy = v[0] / d, v[1] / d
        for s in np.arange(.6, d - .8 + .01, .3):
            fx, fy = _ahead(me, ux, uy, s)
            if 0.0 <= fx < 1.0 and 0.0 <= fy < 1.0 and mask[min(MASK[1] - 1, int(fy * MASK[1])), min(MASK[0] - 1, int(fx * MASK[0]))]:
                return True
        return False

    def start_escape(self, now, intended, mask=None, me=None, duration=1.2):
        """Ausweichmanöver nach Festhängen: quer zur gewollten Richtung (auf die freiere Seite), `duration` Sekunden lang."""
        ang = math.atan2(intended[1], intended[0]) if intended and math.hypot(*intended) > 1e-6 else -math.pi / 2
        best = None
        for off in (90, -90, 135, -135, 180, 45, -45):
            a = ang + math.radians(off)
            free = self._free(mask, me, a, 2.0) if (mask is not None and me is not None) else True
            if free:
                best = (math.cos(a), math.sin(a))
                if off in (90, -90) and self.escapes % 2 == (0 if off == 90 else 1):
                    break
        if best is None:
            a = ang + math.pi
            best = (math.cos(a), math.sin(a))
        self.escape_dir, self.escape_until = best, now + duration
        self.escapes += 1
        return best

    def _route_dir(self, terrain, me, dest, now):
        """Richtung (Kachelvektor) zum nächsten Wegpunkt des A*-Wegs zu `dest` (Kachelvektor vom Spieler); None ohne Weg.
        Der Weg wird 0,25 s lang weiterverwendet, solange das Ziel sich kaum bewegt."""
        r = self._route
        if r and now - r[0] < .25 and math.hypot(dest[0] - r[1][0], dest[1] - r[1][1]) < 1.0:
            return r[2]
        tx_, ty_ = camera.offset(me, dest[0], dest[1])
        target = (min(.97, max(.03, tx_)), min(.97, max(.03, ty_)))
        pts = pathing.route(terrain, me, target, W, H)
        d = None
        if pts and len(pts) > 1:
            for p in pts[1:]:
                v = tile_vec(me, dict(x=p[0], y=p[1]))
                if math.hypot(*v) > .9 or p is pts[-1]:
                    d = v
                    break
        self._route = (now, dest, d)
        return d

    def steer(self, mask, me, vec, dest=None, terrain=None, now=0.0, full=False):
        """Gewünschte Richtung so ändern, dass vor dem Spieler keine Mauer liegt: erst A*-Weg zum Ziel (falls bekannt), sonst seitlich drehen."""
        ang = math.atan2(vec[1], vec[0])
        reach = min(2.6, max(1.0, math.hypot(*dest))) if dest else 2.6
        if full and dest:
            reach = max(1.0, math.hypot(*dest) - .8)                 # ganze Strecke prüfen (Sichtlinie suchen)
        if self._free(mask, me, ang, reach):
            self.side = 0
            return vec
        if dest is not None and terrain:
            d = self._route_dir(terrain, me, dest, now)
            if d is not None and math.hypot(*d) > 1e-3:
                return d
        order = (1, -1) if self.side >= 0 else (-1, 1)
        for k in (25, 50, 75, 100, 130, 160):
            for sgn in order:
                a = ang + math.radians(k) * sgn
                if self._free(mask, me, a):
                    self.side = sgn
                    return math.cos(a), math.sin(a)
        return vec

    # ---- Entscheidung -----------------------------------------------------------------------
    def decide(self, tr, terrain, cfg, now, safety=None, ctx=None):
        """ctx (optional): dict(lead=eigene minus gegnerische Tore)."""
        ctx = ctx or {}
        lead = ctx.get('lead') or 0
        me = tr['me']
        if self.t0 is None:
            self.t0 = now
        rng = ranges.attack_range(cfg.get('brawler'))
        ax, ay = cfg.get('attack') or (0.0, -1.0)
        n = math.hypot(ax, ay) or 1.0
        ax, ay = ax / n, ay / n
        px, py = -ay, ax                                     # quer zur Angriffsrichtung
        classic = bool(cfg.get('classic'))                    # Vergleichsmodus: Taktik wie vor den Änderungen (feste Schwellen, kein Rückzug/Halten/Drehlimit, keine gemerkten Gegner)
        enemies = tr.get('enemies') or []
        if classic:
            enemies = [e for e in enemies if not e.get('stale')]
        mates = tr.get('mates') or []
        ball = tr.get('ball')
        mask = self._walls(terrain)
        ev = sorted(((math.hypot(*tile_vec(me, e)), tile_vec(me, e), e) for e in enemies), key=lambda x: x[0])
        near_d, near_v = (ev[0][0], ev[0][1]) if ev else (99.0, (0.0, 0.0))
        evf = [x for x in ev if not x[2].get('stale')]                # gerade sichtbare Gegner (Schüsse/Fähigkeiten); `ev` enthält auch hochgerechnete (nur für Flucht/Bedrohung)
        near_df = evf[0][0] if evf else 99.0
        out = dict(move=None, shoot=None, why='', carry=False, dest=None, passing=False, pass_to=None)

        bd = bv = None
        if ball:
            bv = tile_vec(me, ball)
            bd = math.hypot(*bv)
            self.mem = (now, bv[0], bv[1])
        elif ev:
            self.mem = (now, near_v[0], near_v[1])

        carry = bd is not None and bd < 1.7 and (not ev or near_d > bd - .3 or near_d > 2.5)
        owner, free = (ball.get('owner'), ball.get('free')) if ball else (None, None)
        if owner == 'me' and bd is not None and bd < 1.2:     # Ball ohne Bögen an mir (ball.BallTracker): ich trage ihn
            carry = True
        elif free is True or owner in ('mate', 'enemy'):     # Bögen sichtbar = liegt frei; oder ein anderer hält ihn
            carry = False
        out['carry'] = carry
        info = brawlers.get(cfg.get('brawler'))
        pool = info.get('hp') or 7000                          # Lebenspunkte des Brawlers (Datenbank): zerbrechliche fliehen früher, Tanks später
        frag = min(1.0, max(0.0, (8000 - pool) / 4000.0))
        hp_flee = .30 + .15 * frag + (.07 if lead >= 1 else 0) - (.05 if lead <= -1 else 0)       # in Führung nichts riskieren, im Rückstand mehr wagen
        safety_flee = .25 + .10 * frag + (.05 if lead >= 1 else 0)
        if classic:
            hp_flee, safety_flee = .35, .25
        hp_low = (tr.get('hp') is not None and tr['hp'] < hp_flee)
        near_e = [x for x in ev if x[0] < 7.0]
        near_m = [md for md in (math.hypot(*tile_vec(me, m)) for m in mates) if md < 7.0]
        outnumbered = len(near_e) >= 2 and len(near_e) > len(near_m) + 1 and not hp_low and not classic

        # Wer hat den Ball? Gegner "trägt", wenn er am Ball klebt und näher dran ist als ich; Mitspieler ebenso (und kein Gegner in der Nähe).
        carrier = None
        enemy_carries = mate_carries = False
        if ball and not carry:
            e_ball = sorted(((math.hypot(*tile_vec(e, ball)), e) for e in enemies), key=lambda x: x[0])
            m_ball = sorted(((math.hypot(*tile_vec(m, ball)), m) for m in mates), key=lambda x: x[0])
            if owner == 'enemy' and e_ball:                  # Halter sicher bekannt (Ball ohne Bögen neben ihm)
                enemy_carries, carrier = True, e_ball[0][1]
            elif owner == 'mate':
                mate_carries = True
            elif free is True:                               # liegt frei: niemand trägt ihn
                pass
            elif e_ball and e_ball[0][0] < 1.8 and e_ball[0][0] < bd - .3:
                enemy_carries, carrier = True, e_ball[0][1]
            elif m_ball and m_ball[0][0] < 1.7 and m_ball[0][0] < bd - 1.0 and (not e_ball or e_ball[0][0] > 2.5):
                mate_carries = True
        want = dest = None

        holding = lambda mode: self.hold_mode == mode and now < self.hold_until and not carry and not classic
        flee_now = near_d < 6.5 and ((safety is not None and safety < safety_flee) or hp_low) and not carry
        if holding('flucht') and near_d < 8.5:
            flee_now = True
        if flee_now:
            fx_ = sum(x[1][0] / max(x[0], .7) ** 2 for x in ev if x[0] < 9.0)              # Schwerpunkt der Bedrohung (nähere zählen mehr), nicht nur der nächste Gegner
            fy_ = sum(x[1][1] / max(x[0], .7) ** 2 for x in ev if x[0] < 9.0)
            fn_ = math.hypot(fx_, fy_)
            if fn_ < 1e-6:
                fx_, fy_, fn_ = near_v[0], near_v[1], max(math.hypot(*near_v), .5)
            want, out['why'] = (-fx_ / fn_ - ax * GOAL_PULL_FLEE, -fy_ / fn_ - ay * GOAL_PULL_FLEE), 'flucht'
            if self.hold_mode != 'flucht' or now >= self.hold_until:
                self.hold_mode, self.hold_until = 'flucht', now + 1.0
        elif (outnumbered and not carry and (tr.get('hp') is None or tr['hp'] < .85 or len(near_e) >= 3)) or (holding('rückzug') and len(near_e) >= 1):
            # in Unterzahl nicht in die Gegner laufen: weg vom Schwerpunkt der Gegner, wenn möglich zum nächsten Mitspieler, sonst Richtung eigenes Tor
            cx_ = sum(x[1][0] for x in near_e) / len(near_e)
            cy_ = sum(x[1][1] for x in near_e) / len(near_e)
            cn = math.hypot(cx_, cy_) or 1.0
            away = (-cx_ / cn, -cy_ / cn)
            mate_v = min((tile_vec(me, m) for m in mates), key=lambda v: math.hypot(*v), default=None)
            if mate_v is not None and math.hypot(*mate_v) > 2.0:
                mn = math.hypot(*mate_v)
                want = (away[0] + mate_v[0] / mn * .8, away[1] + mate_v[1] / mn * .8)
            else:
                want = (away[0] - ax * GOAL_PULL_RETREAT, away[1] - ay * GOAL_PULL_RETREAT)
            out['why'] = 'rückzug'
            if self.hold_mode != 'rückzug' or now >= self.hold_until:
                self.hold_mode, self.hold_until = 'rückzug', now + 1.2
        elif carry:                                          # Ball führen: Richtung Gegnertor, Gegnern ausweichen
            want, out['why'] = (ax, ay), 'ball -> tor'
            dest = (ax * 6.0, ay * 6.0)
            if near_d < 3.0:                                 # Gegner voraus: seitlich vorbei
                side = -(near_v[0] * px + near_v[1] * py)
                want = (ax + px * .9 * (math.copysign(1, side) if abs(side) > .3 else self.dodge),
                        ay + py * .9 * (math.copysign(1, side) if abs(side) > .3 else self.dodge))
        elif enemy_carries:                                  # Gegner läuft mit dem Ball: zwischen ihn und mein Tor, Fernkämpfer halten Abstand
            cv_ = tile_vec(me, carrier)
            cd = math.hypot(*cv_)
            bk = min(3.0, max(1.5, rng * .35))               # Blockpunkt: auf der Seite des eigenen Tors (hinter dem Träger)
            blk = (cv_[0] - ax * bk, cv_[1] - ay * bk)
            if rng > 6.0 and math.hypot(*blk) > 1.0 and cd > 2.0:
                want, dest, out['why'] = blk, blk, 'verteidigen'
            else:
                want, out['why'] = self._kite(cd, cv_, rng, (-ax, -ay), now, mask, me)
                dest, out['why'] = cv_, 'verteidigen ' + out['why']
        elif mate_carries:                                   # Mitspieler hat den Ball: vor ihm laufen (Platz schaffen), nicht hinterher
            lat = bv[0] * px + bv[1] * py
            if abs(lat) > .5:
                self.sup_side = -1 if lat > 0 else 1         # auf der Seite bleiben, auf der ich schon bin
            tgt = (bv[0] + ax * 3.5 + px * self.sup_side * 2.0, bv[1] + ay * 3.5 + py * self.sup_side * 2.0)
            out['why'] = 'begleiten'
            if math.hypot(*tgt) > 1.0:
                want, dest = tgt, tgt
        elif ball:
            want, dest, out['why'] = bv, bv, 'ball holen'
            if near_d < 99 and near_d < bd * .6 and rng >= 5:
                want = self._kite(near_d, near_v, rng, bv, now, mask, me)[0]
        elif ev:
            want, out['why'] = self._kite(near_d, near_v, rng, (ax, ay), now, mask, me)
            dest = near_v
            if near_d <= rng * .97 and not brawlers.shoots_over_walls(cfg.get('brawler')) and self.blocked(mask, me, near_v, near_d):
                want, out['why'] = near_v, 'sichtlinie'            # Mauer dazwischen: Schüsse wären verschwendet -> um die Mauer herum (A*)
        elif self.mem and now - self.mem[0] < 3.0:
            want, dest, out['why'] = (self.mem[1], self.mem[2]), (self.mem[1], self.mem[2]), 'zuletzt gesehen'
        else:                                                # nichts sichtbar: Mitte suchen, senkrecht pendeln
            t = now - self.t0
            sweep = 1.1 * math.sin(t / 2.2)
            adv = 1.0 if t < 6 or math.sin(t / 7.0) > -.3 else 0.0     # früher -0,4: lief beim Suchen rückwärts bis ins eigene Tor (live gesehen)
            want, out['why'] = (ax * adv + px * sweep, ay * adv + py * sweep), 'suche'

        # Schuss: Gegner in Reichweite -> Autoaim/Zielen (Geschosse nur mit freier Bahn: Mauern stoppen sie, geworfene Angriffe nicht);
        # mit Ball: Richtung Gegnertor, wenn die Bahn frei ist
        over = brawlers.shoots_over_walls(cfg.get('brawler'))
        out['blocked'] = False
        if carry:
            # Mit dem Ball führt der Angriff den Ball: nie auf Gegner schießen. Erst zum nächsten Mitspieler passen (freie Bahn, in Reichweite),
            # sonst Richtung Gegnertor, wenn die Bahn frei ist.
            prange = min(rng, PASS_MAX) * .95
            cands = []
            for m in mates:
                mv = tile_vec(me, m)
                md = math.hypot(*mv)
                back = max(0.0, -(mv[0] * ax + mv[1] * ay))      # Kacheln hinter mir (Richtung eigenes Tor)
                if back > PASS_BACK_MAX and not classic:
                    continue
                cands.append((md if classic else md + 2.0 * back, md, mv, m))      # nächster Mitspieler, Rückpässe werden bestraft
            for _sc, md, mv, m in sorted(cands, key=lambda c: c[0]):
                if PASS_MIN <= md <= prange and (over or not self.blocked(mask, me, mv, md)):
                    out['shoot'], out['passing'], out['pass_to'] = mv, True, (round(m['x'], 3), round(m['y'], 3))
                    break
            if out['shoot'] is None and self._free(mask, me, math.atan2(ay, ax), min(rng, 6) + .5):
                out['shoot'] = (ax, ay)
        else:
            for d_, v_, _ in evf:
                if d_ > rng * .97:
                    break
                if over or not self.blocked(mask, me, v_, d_):
                    out['shoot'] = v_
                    break
                out['blocked'] = True
        # Fähigkeiten: wie bisher (Gegner nah). Richtige Nutzung braucht Profile je Brawler (gezielt/sofort/Heilung/Sprung …) – ROADMAP Phase 3.
        out['ability'] = near_df <= max(min(rng, 6.0), 4.5) * .9 or (len([x for x in evf if x[0] < 7.0]) >= 2)
        out['hurt'] = hp_low or (tr.get('hp') is not None and tr['hp'] < .65 and near_d < 6)
        out['near_d'] = near_df
        out['ctx'] = dict(hp_flee=round(hp_flee, 2), safety_flee=round(safety_flee, 2), safety=None if safety is None else round(safety, 1),
                          hp=None if tr.get('hp') is None else round(tr['hp'], 2), rng=rng, near=round(near_d, 1), outnumbered=bool(outnumbered),
                          enemy_carries=bool(enemy_carries), mate_carries=bool(mate_carries), carry=bool(carry), n_e=len(near_e), n_m=len(near_m),
                          ball=None if bd is None else round(bd, 1), ball_owner=owner, ball_free=free, lead=lead)
        if now < self.escape_until and self.escape_dir is not None:      # festgehangen: kurz in eine freie Richtung ausweichen
            want, dest, out['why'] = self.escape_dir, None, 'befreien'
        if want is not None and math.hypot(*want) > 1e-3:
            out['move'] = self.steer(mask, me, want, dest, terrain, now, full=out['why'] == 'sichtlinie')
        out['dest'] = dest
        if out['move'] is not None and not classic:
            out['move'] = self._limit_turn(out['move'], now, out['why'])
        else:
            self.prev_dir = None
        return out

    def _limit_turn(self, mv, now, why):
        """Laufrichtung höchstens TURN_RATE pro Sekunde drehen (außer in dringenden Aktionen): Umschalten zwischen Aktionen ergab sonst Hin und Her."""
        ang = math.atan2(mv[1], mv[0])
        dt = now - self.prev_t
        self.prev_t = now
        same = self.prev_why is not None and why.split(' ')[0] == self.prev_why.split(' ')[0]
        self.prev_why = why
        # Live gesehen: nach Pass/Schuss lag der freie Ball hinter dem Spieler, das Drehlimit (240°/s) ließ ihn ~0,7 s lang wegdrehen.
        # Das Limit soll nur das Hin und Her BEIM WECHSEL zwischen Aktionen dämpfen – innerhalb derselben Aktion gilt die Richtung sofort.
        if self.prev_dir is None or dt > .6 or dt <= 0 or same or why.split(' ')[0] in URGENT or why in URGENT:
            self.prev_dir = ang
            return mv
        diff = math.remainder(ang - self.prev_dir, math.tau)
        lim = TURN_RATE * dt
        if abs(diff) > lim:
            ang = self.prev_dir + math.copysign(lim, diff)
            n = math.hypot(*mv)
            mv = (math.cos(ang) * n, math.sin(ang) * n)
        self.prev_dir = ang
        return mv

    def _kite(self, d, v, rng, adv, now, mask=None, me=None):
        """Abstand zu einem Gegner halten: Fernkämpfer bleiben knapp unter ihrer Reichweite, Nahkämpfer rücken vor.
        Ausweichseite: alle 1,4 s wechseln, aber nie in eine Mauer hinein."""
        if now - self.last_dodge > 1.4:
            self.dodge, self.last_dodge = -self.dodge, now
        ux, uy = (v[0] / d, v[1] / d) if d > 1e-3 else (1.0, 0.0)
        perp = (-uy * self.dodge, ux * self.dodge)
        if mask is not None and me is not None and not self._free(mask, me, math.atan2(perp[1], perp[0]), 1.8):
            self.dodge, self.last_dodge = -self.dodge, now
            perp = (-perp[0], -perp[1])
        keep = max(2.0, rng * .8)
        if rng <= 6.0:                                       # Nahkämpfer/Tanks: ran, seitlich ausweichen
            return (ux + perp[0] * .5, uy + perp[1] * .5), 'nahkampf'
        if d > rng * .95:
            return (ux + adv[0] * .2, uy + adv[1] * .2), 'ran'
        if d < keep * .7:
            return (-ux + perp[0] * .8, -uy + perp[1] * .8), 'abstand'
        return perp, 'ausweichen'
