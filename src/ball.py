"""Ball verfolgen (Phase 1): statt in jedem Bild den 'besten' Kandidaten zu nehmen, wird der Ball in Weltkoordinaten verfolgt.

Vorher sprang der gemeldete Ball in ~25 % der Takte um mehr als 60 px – meist zwischen falschen Kandidaten hin und her (Analyse der
Aufzeichnungen, tools/replay_metrics.py). Jetzt:
  - Kandidaten (scene.ball_candidates) werden in Weltpunkte umgerechnet (Bildpunkt minus Kamerasumme aus motion.py);
  - ein laufender Ball nimmt nur Kandidaten in seiner Nähe an (Torradius wächst mit der Zeit ohne Sichtung und dem Tempo des Balls);
  - ein weit entfernter Kandidat ersetzt den Ball erst, wenn er mehrere Bilder lang an derselben Stelle bestätigt wurde
    (oder der Ball schon länger verloren ist und der Kandidat sehr gut aussieht);
  - ein neuer Ball braucht 2 übereinstimmende Bilder (ein einzelner Fehltreffer erscheint nicht);
  - verschwindet der Ball neben einer Figur, hält sie ihn vermutlich: er folgt dann dieser Figur ('owner' = me/mate/enemy);
  - sonst rollt er mit abklingender Geschwindigkeit weiter und bleibt kurz liegen.
Frei oder gehalten: ein frei liegender Ball hat zwei weiße Bögen um sich (auf jeder Karte, die Kugel selbst sieht je Karte anders aus);
hält ein Spieler den Ball, fehlen die Bögen. Kandidaten tragen darum 'arcs' (scene.ball_candidates):
  - Messung MIT Bögen -> free=True, kein Halter;
  - Messung OHNE Bögen direkt neben einer Figur -> free=False, state='held', owner = diese Figur (auch 'me': ich trage den Ball);
  - ein neuer Ball startet nur aus einem Kandidaten mit Bögen (oder ohne Bögen neben einer Figur, dann mehrfach bestätigt).
Ausgabe: dict(x, y, r, vx, vy, state, owner, free) in Bruchteilen des aktuellen Bildes (wie scene.find_ball) oder None.
free: True (Bögen gesehen), False (gehalten), None (unklar)."""
import math

import camera
import scene

TILE_PX = scene.TILE_W * 1448.0           # Kachel in Bildpunkten (1448er Bild)
GATE_PX = 45.0                            # Grundradius (1448er Bildpunkte) ...
GATE_GROW = 900.0                         # ... wächst je Sekunde ohne Sichtung (geschossene Bälle sind schnell)
SWITCH_FRAMES = 3                         # so oft muss ein entfernter Kandidat an derselben Stelle stehen, um den Ball zu ersetzen
SWITCH_PX = 25.0                          # 'dieselbe Stelle' zwischen zwei Bildern
NEW_FRAMES = 2                            # neuer Ball: so viele übereinstimmende Bilder
STRONG = 1.6                              # so gute Kandidaten dürfen sofort einen verlorenen Ball neu setzen
HOLD_RADIUS = 1.4                         # Ball verschwindet höchstens so viele Kacheln neben einer Figur -> sie hält ihn
HOLD_RADIUS_ME = .9                       # für mich enger: live hielt der Tracker verschwundene Bälle 1-1,4 Kacheln neben mir für 'meine'
                                          # -> Bot glaubte zu tragen und schoss ins Leere (21 von 64 Schüssen)
HOLD_MAX_SPEED = 250.0                    # Bildpunkte/s (1448er Bild): schneller fliegende Bälle (geschossen) hält niemand
CARRY_OFFSET = .35                        # gehaltener Ball sitzt ~0,35 Kacheln vor den Füßen (nicht am alten Abstand)
HOLD_S = 2.5                              # so lange folgt der Ball einer Figur ohne Sichtung
ROLL_TAU = .35                            # rollender Ball bremst mit dieser Zeitkonstante
LOST_S = .6                               # so lange ohne Sichtung (und ohne Halter) bleibt der Ball gemeldet (state='predicted')
VEL_ALPHA = .5                            # Glättung der Ballgeschwindigkeit
LOOK_N = 3                                # so viele sichere Sichtungen (Bögen + Kugel), dann gilt das gelernte Aussehen
LOOK_ALPHA = .15                          # Lerntempo des Aussehens
R_PRIOR = (11.5, 26.0)                    # Ballradius (Bildpunkte bei 1448 Breite), solange noch nichts gelernt ist (Zoom ist fest)
NOARC_GATE = 25.0                         # Kugel ohne Bögen und ohne Halter: nur so nah an der Vorhersage (verdeckte Bögen), sonst Effekt


def look_ok(look, model, strict=True):
    """Passt das Aussehen eines Kandidaten zum gelernten Ball? Größe (der Kamera-Zoom ist fest), Farbe, Helligkeit, Glanz.
    strict=False (Kandidat mit Bögen): nur die Größe grob prüfen."""
    if model is None or look is None:
        return True
    r, hue, sat, val, vstd = look
    mr, mh, ms, mv, mstd = model
    if not (.7 * mr <= r <= 1.4 * mr):
        return False
    if not strict:
        return True
    dh = abs((hue - mh + 90) % 180 - 90)
    return dh <= 15 and abs(val - mv) <= 45 and vstd >= .4 * mstd and abs(sat - ms) <= 60


OWNER_NAME = {'mates': 'mate', 'enemies': 'enemy'}   # planner/strategy expect 'me'/'mate'/'enemy' (the simulator found the mismatch)


BALL_RADIUS_TILES = .4                    # data/game/brawl_ball.json: ball collision radius 120 units = 0.4 tiles
SIZE_TOL = (.7, 1.5)                      # measured radius / expected radius (partly hidden balls look smaller, glow larger)


def expected_radius_px(x, y, w=1448.0):
    """Expected ball radius in pixels at screen position (x, y) (fractions): 0.4 tiles converted by the camera model (perspective)."""
    sx, _ = camera.offset(dict(x=x, y=y), BALL_RADIUS_TILES, 0.0)
    return abs(sx - x) * w


def size_ok(c, w=1448.0):
    """Candidate radius plausible for the ball at its screen position? (rejects small effect orbs and big blobs on any map)"""
    r = (c.get('look') or [None])[0] if c.get('look') else (c.get('r') or 0) * w
    if not r:
        return True
    e = expected_radius_px(c['x'], c['y'], w)
    return SIZE_TOL[0] * e <= r <= SIZE_TOL[1] * e


class BallTracker:
    def __init__(self):
        self.reset()

    def reset(self, keep_look=True):
        if not keep_look or not hasattr(self, 'look'):
            self.look, self.look_n = None, 0              # gelerntes Aussehen (bleibt über verlorene Bälle hinweg im selben Kampf)
        self.free = None
        self.pos = None                    # Weltpunkte (x, y)
        self.vel = (0.0, 0.0)
        self.r = None
        self.seen = None
        self.owner = None                  # (art, Figur-id oder None, Abstand-Vektor in Weltpunkten)
        self.pending = None                # (x, y, n) Kandidat für einen Ballwechsel/neuen Ball
        self.switches = 0
        self.free = None

    def update(self, cands, now, w, h, cam=(0.0, 0.0), figs=None):
        """cands: scene.ball_candidates(...); figs: dict(me=Figur, mates=[...], enemies=[...]) des aktuellen Bildes (Bruchteile)."""
        k = w / 1448.0
        figs = figs or {}
        to_w = lambda c: (c['x'] * w - cam[0], c['y'] * h - cam[1])
        model = self.look if self.look_n >= LOOK_N else None
        # Effekte, die dem Ball nicht gleichen, fallen weg. Reine Bogen-Kandidaten (kind 'arcs') haben keinen gemessenen Kugelradius
        # (nur aus dem Bogenring geschätzt) -> dort keine Größenprüfung.
        self.last_cands = [dict(x=round(c['x'], 4), y=round(c['y'], 4), kind=c.get('kind'), arcs=c.get('arcs'), score=round(float(c['score']), 2),
                                look=c.get('look') and [round(v, 1) for v in c['look']]) for c in cands]          # für hardcases/live
        n_before = len([c for c in cands if c.get('arcs')])
        cands = [c for c in cands if c.get('kind') == 'arcs' or look_ok(c.get('look'), model, strict=not c.get('arcs', 1))]
        if model is not None and len([c for c in cands if c.get('arcs')]) < n_before:
            self.rejected_lookalike = getattr(self, 'rejected_lookalike', 0) + 1
        cands = [c for c in cands if c.get('kind') == 'arcs' or size_ok(c, w)]     # exact expected size: 0.4 tiles through the camera model
        wc = [(to_w(c), c) for c in cands]
        meas = None
        if self.pos is not None:
            age = now - self.seen
            px, py = self._predict(now)
            gate = (GATE_PX + GATE_GROW * min(age, .6)) * k + math.hypot(*self.vel) * min(age, .6)
            near = [(math.hypot(p[0] - px, p[1] - py), p, c) for p, c in wc]
            tight = NOARC_GATE * k + math.hypot(*self.vel) * min(age, .3)
            inside = [x for x in near if x[0] < gate and (x[2].get('arcs', 1) or x[0] < tight or self._holder_at(x[1], figs, w, h, cam))]
            if inside:                                                     # bester Kandidat: Güte minus Entfernung
                meas = max(inside, key=lambda x: x[2]['score'] - x[0] / (80.0 * k))
                self.pending = None
            else:
                best = max((x for x in wc if x[1].get('arcs', 1)), key=lambda x: x[1]['score'], default=None)   # Wechsel nur zu einem FREI liegenden Ball (mit Bögen)
                if best is not None:
                    if self._confirm(best, k) >= SWITCH_FRAMES or (age > .5 and best[1]['score'] >= STRONG and self.owner is None):
                        meas = (0.0, best[0], best[1])
                        self.switches += 1
                        self.vel = (0.0, 0.0)
                        self.pending = None
        else:
            start = [x for x in wc if x[1].get('arcs', 1) or (x[1].get('kind') == 'model' and x[1].get('conf', 0) >= .6)
                     or self._holder_at(x[0], figs, w, h, cam)]     # ohne Bögen nur neben einer Figur (oder sicherer Modell-Ball)
            best = max(start, key=lambda x: x[1]['score'], default=None)
            need = NEW_FRAMES if best is not None and best[1].get('arcs', 1) else NEW_FRAMES + 1
            if best is not None and (self._confirm(best, k) >= need or best[1]['score'] >= STRONG + .3):
                meas = (0.0, best[0], best[1])
                self.pending = None
        if meas is not None:
            (mx, my), c = meas[1], meas[2]
            if self.pos is not None and self.seen is not None and 0 < now - self.seen < .3:
                dt = now - self.seen
                vx, vy = (mx - self.pos[0]) / dt, (my - self.pos[1]) / dt
                self.vel = (VEL_ALPHA * vx + (1 - VEL_ALPHA) * self.vel[0], VEL_ALPHA * vy + (1 - VEL_ALPHA) * self.vel[1])
            elif self.pos is None:
                self.vel = (0.0, 0.0)
            self.pos, self.r, self.seen, self.owner = (mx, my), c['r'], now, None
            if c.get('arcs', None) is None:
                self.free = None
            elif c['arcs']:
                self.free = True                                           # Bögen sichtbar: liegt frei
                if c.get('look') is not None and c.get('kind') != 'arcs':  # sichere Sichtung: Aussehen lernen
                    self._learn(c['look'])
            else:
                self.owner = self._holder(figs, w, h, cam)                 # keine Bögen: wer steht dran?
                self.free = False if self.owner is not None else None
                if self.owner is not None:
                    return self._out(now, w, h, cam, 'held')
            return self._out(now, w, h, cam, 'seen')
        if self.pos is None:
            return None
        age = now - self.seen
        if self.owner is None and age < .4:                                # gerade verschwunden: neben wem?
            self.owner = self._holder(figs, w, h, cam)
            if self.owner is not None:
                self.free = False
        if self.owner is not None:
            f = self._find(figs, self.owner)
            if f is not None and age < HOLD_S:
                fx, fy = f['x'] * w - cam[0], f['y'] * h - cam[1]
                self.pos, self.vel = (fx + self.owner[2][0], fy + self.owner[2][1]), (0.0, 0.0)
                return self._out(now, w, h, cam, 'held')
            if age >= HOLD_S or f is None and age > .6:
                self.owner = None
        if age > LOST_S and self.owner is None:
            self.reset()
            return None
        if self.owner is not None:                                         # Halter gerade nicht sichtbar: Ball bleibt bei der letzten Stelle
            return self._out(now, w, h, cam, 'held')
        return self._out(now, w, h, cam, 'predicted')

    def _learn(self, look):
        if self.look is None:
            self.look = tuple(look)
        else:
            a = LOOK_ALPHA if self.look_n >= LOOK_N else 1.0 / (self.look_n + 1)
            hue = self.look[1] + a * ((look[1] - self.look[1] + 90) % 180 - 90)
            self.look = tuple(m + a * (v - m) for m, v in zip(self.look, look))[:1] + (hue % 180,) + tuple(
                m + a * (v - m) for m, v in zip(self.look[2:], look[2:]))
        self.look_n += 1

    def _confirm(self, best, k):
        (x, y), c = best
        p = self.pending
        if p is not None and math.hypot(x - p[0], y - p[1]) < SWITCH_PX * k:
            self.pending = (x, y, p[2] + 1)
        else:
            self.pending = (x, y, 1)
        return self.pending[2]

    def _predict(self, now):
        age = now - self.seen
        s = ROLL_TAU * (1 - math.exp(-age / ROLL_TAU))
        return self.pos[0] + self.vel[0] * s, self.pos[1] + self.vel[1] * s

    def _holder_at(self, p, figs, w, h, cam):
        saved = self.pos
        self.pos = p
        try:
            return self._holder(figs, w, h, cam)
        finally:
            self.pos = saved

    def _holder(self, figs, w, h, cam):
        best = None
        for kind in ('me', 'mates', 'enemies'):
            items = [figs.get('me')] if kind == 'me' else (figs.get(kind) or [])
            for f in items:
                if not f or f.get('stale'):
                    continue
                fx, fy = f['x'] * w - cam[0], f['y'] * h - cam[1]
                dx, dy = self.pos[0] - fx, self.pos[1] - fy
                d = camera.tiles(dict(x=(self.pos[0] + cam[0]) / w, y=(self.pos[1] + cam[1]) / h), f)   # Kameramodell (Perspektive)
                limit = HOLD_RADIUS_ME if kind == 'me' else HOLD_RADIUS
                if d < limit and (best is None or d < best[0]):
                    n = math.hypot(dx, dy) or 1.0                  # Ball an die Füße des Halters setzen, nicht an den alten Abstand
                    off = min(1.0, CARRY_OFFSET / max(d, 1e-6))
                    best = (d, (kind, f.get('id'), (dx * off, dy * off)))
        if best is not None and math.hypot(*self.vel) * (w / 1448.0) > HOLD_MAX_SPEED * (w / 1448.0):
            return None                                            # Ball fliegt (geschossen): nicht 'gehalten'
        return best[1] if best else None

    @staticmethod
    def _find(figs, owner):
        kind, fid, _ = owner
        if kind == 'me':
            return figs.get('me')
        items = [f for f in figs.get(kind) or [] if not f.get('stale')]
        if fid is not None:
            for f in items:
                if f.get('id') == fid:
                    return f
            return None
        return items[0] if len(items) == 1 else None

    def _out(self, now, w, h, cam, state):
        x, y = (self._predict(now) if state == 'predicted' else self.pos)
        free = self.free if state != 'held' else False
        return dict(x=(x + cam[0]) / w, y=(y + cam[1]) / h, r=self.r, vx=self.vel[0] / w, vy=self.vel[1] / h, state=state,
                    owner=OWNER_NAME.get(self.owner[0], self.owner[0]) if self.owner else None, free=free)
