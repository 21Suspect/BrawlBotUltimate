"""Brawl-Ball-Taktik ohne KI: aus Figuren, Ball, Mauern und Reichweite wird pro Takt eine Entscheidung (Laufrichtung, Schuss, Fähigkeiten).

Alle Richtungen sind Kachelvektoren (tx nach rechts, ty nach unten) auf der Bodenebene; die schräge Kamera staucht
senkrechte Strecken um TILE_VY (scene.py). Aktuelle Karte: Tore oben/unten, das eigene Team startet unten -> Angriffsrichtung = Bildschirm oben (0, -1);
per Konfiguration 'attack' = [ax, ay] änderbar."""
import math
import cv2
import numpy as np

import ranges
import scene

W, H = 1448.0, 664.0
TW, VY = scene.TILE_W, scene.TILE_VY
FY = W / H                                   # Bruchteil der Höhe pro Bruchteil der Breite
MASK = (290, 133)


def tile_vec(a, b):
    """Kachelvektor von Figur a nach b (Bruchteile -> Kacheln, senkrecht entstaucht)."""
    return (b['x'] - a['x']) / TW, (b['y'] - a['y']) / (TW * VY * FY)


class Strategy:
    def __init__(self):
        self.reset()

    def reset(self):
        self.t0 = None
        self.dodge = 1.0
        self.last_dodge = 0.0
        self.mem = None                      # (t, tx, ty) zuletzt gesehener Ball/Gegner
        self.side = 0                        # bevorzugte Ausweichseite um Hindernisse
        self._mask_key = None
        self._mask = None

    # ---- Hindernisse ------------------------------------------------------------------------
    def _walls(self, terrain):
        if not terrain:
            return None
        key = id(terrain)
        if key != self._mask_key:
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
            fx = me['x'] + math.cos(ang) * s * TW
            fy = me['y'] + math.sin(ang) * s * TW * VY * FY
            if not (0.02 < fx < .98 and 0.02 < fy < .98):
                return False
            if mask[min(MASK[1] - 1, int(fy * MASK[1])), min(MASK[0] - 1, int(fx * MASK[0]))]:
                return False
        return True

    def steer(self, mask, me, vec):
        """Gewünschte Richtung so drehen, dass vor dem Spieler keine Mauer liegt."""
        ang = math.atan2(vec[1], vec[0])
        if self._free(mask, me, ang):
            self.side = 0
            return vec
        order = (1, -1) if self.side >= 0 else (-1, 1)
        for k in (25, 50, 75, 100, 130, 160):
            for sgn in order:
                a = ang + math.radians(k) * sgn
                if self._free(mask, me, a):
                    self.side = sgn
                    return math.cos(a), math.sin(a)
        return vec

    # ---- Entscheidung -----------------------------------------------------------------------
    def decide(self, tr, terrain, cfg, now, safety=None):
        me = tr['me']
        if self.t0 is None:
            self.t0 = now
        rng = ranges.attack_range(cfg.get('brawler'))
        ax, ay = cfg.get('attack') or (0.0, -1.0)
        n = math.hypot(ax, ay) or 1.0
        ax, ay = ax / n, ay / n
        px, py = -ay, ax                                     # quer zur Angriffsrichtung
        enemies = tr.get('enemies') or []
        ball = tr.get('ball')
        mask = self._walls(terrain)
        ev = sorted(((math.hypot(*tile_vec(me, e)), tile_vec(me, e)) for e in enemies), key=lambda x: x[0])
        near_d, near_v = ev[0] if ev else (99.0, (0.0, 0.0))
        out = dict(move=None, shoot=None, why='', carry=False)

        bd = None
        if ball:
            bv = tile_vec(me, ball)
            bd = math.hypot(*bv)
            self.mem = (now, bv[0], bv[1])
        elif ev:
            self.mem = (now, near_v[0], near_v[1])

        carry = bd is not None and bd < 1.7 and (not ev or near_d > bd - .3 or near_d > 2.5)
        out['carry'] = carry
        hp_low = (tr.get('hp') is not None and tr['hp'] < .35)
        want = None

        if near_d < 6.5 and ((safety is not None and safety < .25) or hp_low) and not carry:
            want, out['why'] = (-near_v[0] / max(near_d, .5) - ax * .6, -near_v[1] / max(near_d, .5) - ay * .6), 'flucht'
        elif carry:                                          # Ball führen: Richtung Gegnertor, Gegnern ausweichen
            want, out['why'] = (ax, ay), 'ball -> tor'
            if near_d < 3.0:                                 # Gegner voraus: seitlich vorbei
                side = -(near_v[0] * px + near_v[1] * py)
                want = (ax + px * .9 * (math.copysign(1, side) if abs(side) > .3 else self.dodge),
                        ay + py * .9 * (math.copysign(1, side) if abs(side) > .3 else self.dodge))
        elif ball:
            want, out['why'] = bv, 'ball holen'
            if near_d < 99 and near_d < bd * .6 and rng >= 5:
                want = self._kite(near_d, near_v, rng, bv, now)[0]
        elif ev:
            want, out['why'] = self._kite(near_d, near_v, rng, (ax, ay), now)
        elif self.mem and now - self.mem[0] < 3.0:
            want, out['why'] = (self.mem[1], self.mem[2]), 'zuletzt gesehen'
        else:                                                # nichts sichtbar: Mitte suchen, senkrecht pendeln
            t = now - self.t0
            sweep = 1.1 * math.sin(t / 2.2)
            adv = 1.0 if t < 6 or math.sin(t / 7.0) > -.3 else -.4
            want, out['why'] = (ax * adv + px * sweep, ay * adv + py * sweep), 'suche'

        # Schuss: Gegner in Reichweite -> Autoaim/Zielen; mit Ball: Richtung Gegnertor, wenn die Bahn frei ist
        if near_d <= rng * .97:
            out['shoot'] = near_v
        elif carry and self._free(mask, me, math.atan2(ay, ax), min(rng, 6) + .5):
            out['shoot'] = (ax, ay)
        out['ability'] = near_d <= max(min(rng, 6.0), 4.5) * .9
        out['hurt'] = hp_low or (tr.get('hp') is not None and tr['hp'] < .65 and near_d < 6)
        out['near_d'] = near_d
        if want is not None and math.hypot(*want) > 1e-3:
            out['move'] = self.steer(mask, me, want)
        return out

    def _kite(self, d, v, rng, adv, now):
        """Abstand zu einem Gegner halten: Fernkämpfer bleiben knapp unter ihrer Reichweite, Nahkämpfer rücken vor."""
        if now - self.last_dodge > 1.4:
            self.dodge, self.last_dodge = -self.dodge, now
        ux, uy = (v[0] / d, v[1] / d) if d > 1e-3 else (1.0, 0.0)
        perp = (-uy * self.dodge, ux * self.dodge)
        keep = max(2.0, rng * .8)
        if rng <= 6.0:                                       # Nahkämpfer/Tanks: ran, seitlich ausweichen
            return (ux + perp[0] * .5, uy + perp[1] * .5), 'nahkampf'
        if d > rng * .95:
            return (ux + adv[0] * .2, uy + adv[1] * .2), 'ran'
        if d < keep * .7:
            return (-ux + perp[0] * .8, -uy + perp[1] * .8), 'abstand'
        return perp, 'ausweichen'
