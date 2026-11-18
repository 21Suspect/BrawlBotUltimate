"""Spieler, Mitspieler und Gegner finden – ohne KI, nur über die Farben der Lebensbalken (wenige Millisekunden).

Gegner:     roter Lebensbalken (≈ #E01028) mit dunklem Rand, darüber die weiße Zahl.
Mitspieler: blauer/cyanfarbener Lebensbalken.
Spieler:    grüner Name (≈ #10E838) mit schwarzer Schrift-Umrandung über dem grünen Balken.

Eingabe: aufrechtes BGR-Bild (Querformat, beliebige Größe). Alle Längen sind auf ein 2000 Pixel breites Bild
bezogen und werden automatisch umgerechnet. Ausgabe: Positionen als Bruchteile des Bildes (x nach rechts,
y nach unten, 0..1). Jede Figur hat einen Mittelpunkt (x, y) = Mitte ihrer Standfläche und eine ovale
Trefferfläche (rx = Halbachse als Bruchteil der Bildbreite, ry = als Bruchteil der Bildhöhe).

`Tracker` merkt sich den Zustand (Kampf an/aus). In Menüs gibt es viele rote/grüne Knöpfe; darum zählt ein
Kampf erst, wenn der eigene Name (mit schwarzer Umrandung) in zwei Bildern hintereinander gefunden wurde.
"""
import math

import cv2
import numpy as np

REF_W = 2000.0                    # Bezugsbreite für alle Maße unten

# Lage/Größe der Standfläche relativ zum Lebensbalken (am Spiel gemessen; bw = Balkenbreite in Pixeln)
FEET_DY = 1.32                    # Standfläche liegt so viele Balkenbreiten unter der Balkenmitte
RX = 0.62                         # Halbachsen der Trefferfläche in Balkenbreiten
RY = 0.42
BAR_MIN_W = 0.036                 # kleinste Balkenbreite (Bruchteil der Bildbreite) – schützt bei fast leeren Balken
BAR_MAX_W = 0.050                 # breiter als das ist kein Balken: Verlängerung lief in den dunklen Körper -> Normbreite
BAR_STD_W = 0.042                 # Normbreite eines vollen Gegner-/Mitspielerbalkens
ME_BAR_W = 0.047                  # Balkenbreite des eigenen Balkens (Bruchteil der Bildbreite)
ME_FEET_DY = 0.168                # Standfläche unter der Namensmitte (Bruchteil der Bildhöhe)
GREEN_MAX = 0.02                  # mehr leuchtend grüne Fläche (Anteil am Bild) ist kein Kampf: Belohnungs-/Siegerbilder mit grünem Hintergrund und grüner Schrift


def _components(mask, min_w, max_w, min_h, max_h, min_ratio, min_fill):
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (min_w <= w <= max_w and min_h <= h <= max_h) or w / max(h, 1) < min_ratio:
            continue
        if area / float(w * h) < min_fill:
            continue
        out.append((x, y, w, h))
    return out


def _figure(w, h, cx_px, cy_px, bw_px):
    """Mittelpunkt (Standfläche) und Oval aus Balkenmitte und Balkenbreite."""
    bw_px = min(max(bw_px, .8 * BAR_STD_W * w), 1.12 * BAR_STD_W * w)       # Balken sind fast gleich breit; Ausreißer = Messfehler
    fy = cy_px + FEET_DY * bw_px
    return dict(x=cx_px / w, y=fy / h, rx=RX * bw_px / w, ry=RY * bw_px / h, bar_x=cx_px / w, bar_y=cy_px / h)


def _bars(img, mask, u, min_avg_dark=.4, white=None):
    """Alle Lebensbalken einer Farbe: Liste von (x1, x2, y, hoehe) in Pixeln."""
    h, w = img.shape[:2]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((max(2, int(3 * u)), max(3, int(5 * u))), np.uint8))
    found = []
    for x, y, bw, bh in _components(mask, 14 * u, 170 * u, 4 * u, 20 * u, 3.0, .35):
        if y > .92 * h:                                          # ganz unten: Büsche/Kulisse neben dem 'Verl.'-Knopf (der selbst weiße Schrift hat)
            continue
        if y < .25 * h and (x < .20 * w or x > .80 * w):         # Porträts (mit blauem/rotem Rahmen und Namen darunter) / Spielstand in den oberen Ecken
            continue
        o = max(1, int(1.5 * u))
        up = img[max(0, y - 2 * o):max(1, y - o + 1), x:x + bw].max(axis=2)
        dn = img[min(h - 1, y + bh + o - 1):min(h, y + bh + 2 * o), x:x + bw].max(axis=2)
        left = img[y:y + bh, max(0, x - 2 * o):max(1, x - o + 1)].max(axis=2)
        # echter Balken: dunkler Rand oben/unten/links (durch die Videokompression unscharf -> Mittelwert)
        if ((up < 140).mean() + (dn < 140).mean() + (left < 150).mean()) / 3 < min_avg_dark:
            continue
        # Balken nach rechts bis zum dunklen Rand verlängern (bei halber Gesundheit ist nur die linke Hälfte gefüllt)
        ym = min(h - 1, y + bh // 2)
        row = img[ym, :, :]
        x2, limit = x + bw, min(w - 1, int(x + 150 * u))
        while x2 < limit and (row[x2].max() < 120):
            x2 += 1
        x1 = max(0, x - int(2 * u))
        if x2 - x1 > BAR_MAX_W * w:
            x2 = x1 + int(BAR_STD_W * w)
        if white is not None:                                    # über jedem echten Balken steht die Lebenszahl (weiß mit dunklem Rand)
            y0, y1 = max(0, int(y - 30 * u)), max(0, int(y - 2 * u))
            if int(white[y0:y1, x1:min(w, x2)].sum()) < LABEL_MIN_WHITE:
                continue
        found.append((x1, x2, y, bh))
    return found


USE_RING_ONLY = False              # Figuren nur über den Bodenring: in Messungen mehr falsche (Büsche, Blockkanten) als richtige Treffer -> aus
LABEL_MIN_WHITE = 12              # so viele weiße Pixel (Zahl/Name) müssen über einem Balken stehen, sonst ist es kein Lebensbalken (Büsche, Kulisse)
RING_MIN_Y = .12                  # Ringe oberhalb dieser Bildhöhe (Spielstand, Porträts, Bahnen) zählen nicht


def _ring_candidates(hsv, kind, w, h):
    """Bodenringe unter Figuren ohne (lesbaren) Lebensbalken, z. B. fast leerer Balken: ovale Ringe (hohl, ~1,3 : 1) in der Farbe von
    Mitspielern (cyan) bzw. Gegnern (rot). Strenge Formprüfung, weil Büsche (cyan) und rote Bahnen ähnliche Farben haben."""
    u = w / REF_W
    m = cv2.morphologyEx(_ring_mask(hsv, kind), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if not (90 * u <= bw <= 135 * u and 66 * u <= bh <= 100 * u) or not (1.1 <= bw / bh <= 1.6):
            continue
        if not (.18 <= a / float(bw * bh) <= .45):               # Ring: hohl
            continue
        if (y + bh / 2) / h < RING_MIN_Y:
            continue
        cx, cy = x + bw / 2, y + bh / 2
        out.append(dict(x=cx / w, y=cy / h, rx=bw / 2 / w, ry=bh / 2 / h, bar_x=cx / w, bar_y=(cy - FEET_DY * BAR_STD_W * w) / h, ring_only=True))
    return out


def detect(img, hsv=None):
    """Ein Bild auswerten -> dict(me, mates, enemies). Jede Figur: x, y, rx, ry, bar_x, bar_y (Bruchteile)."""
    h, w = img.shape[:2]
    u = w / REF_W
    hsv_all = hsv if hsv is not None else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    b, g, r = img[:, :, 0].astype(np.int16), img[:, :, 1].astype(np.int16), img[:, :, 2].astype(np.int16)

    # ---- Gegner: roter Balken --------------------------------------------------------------
    white = (hsv_all[:, :, 2] >= 210) & (hsv_all[:, :, 1] <= 80)
    red = ((r > 170) & (g < 75) & (b < 120) & (r - g > 130) & (r - b > 100)).astype(np.uint8) * 255
    enemies = []
    for x1, x2, y, bh in _bars(img, red, u, white=white):
        bw = max(x2 - x1, BAR_MIN_W * w)
        enemies.append(_figure(w, h, (x1 + x2) / 2, y + bh / 2, bw))

    # ---- Mitspieler: blauer/cyanfarbener Balken ---------------------------------------------
    blue = ((b > 200) & (g > 120) & (g < 225) & (r < 110) & (b - r > 120)).astype(np.uint8) * 255
    blue |= cv2.inRange(hsv if hsv is not None else cv2.cvtColor(img, cv2.COLOR_BGR2HSV), (84, 100, 140), (100, 215, 255))   # blassere Cyan-Töne (Mitspieler)
    mates = []
    for x1, x2, y, bh in _bars(img, blue, u, .5, white=white):
        bw = max(x2 - x1, BAR_MIN_W * w)
        mates.append(_figure(w, h, (x1 + x2) / 2, y + bh / 2, bw))

    # ---- Spieler: grüner Name mit schwarzer Umrandung ----------------------------------------
    green = ((g > 190) & (r < 90) & (b < 130) & (g - r > 120)).astype(np.uint8) * 255
    green_frac = float((green > 0).mean())                  # Kampfbilder: < 0,5 %; grüne Belohnungsbilder (Sternbelohnung): 4-12 % je nach Glanz
    closed = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((max(1, int(5 * u)), max(3, int(14 * u))), np.uint8))
    best = None
    for x, y, bw, bh in _components(closed, 40 * u, 260 * u, 6 * u, 40 * u, 2.0, .35):
        dark = (img[y:y + bh, x:x + bw].max(axis=2) < 70).mean()        # Schrift hat schwarze Umrandung, Knöpfe nicht
        if dark < .04:
            continue
        if best is None or bw * bh > best[2] * best[3]:
            best = (x, y, bw, bh)
    me = None
    if best and green_frac <= GREEN_MAX:
        x, y, bw, bh = best
        cx, cy = x + bw / 2, y + bh / 2
        # Eigener Balken: unter dem Namen orange Munitionsbalken (Mutprobe gegen grüne Knöpfe/Effekte)
        sy0, sy1 = y + bh, min(h, int(y + bh + 7 * bh))
        strip = img[sy0:sy1, max(0, int(x - .1 * bw)):x + bw + int(.1 * bw)].astype(np.int16)
        ammo = int(((strip[:, :, 2] > 190) & (strip[:, :, 1] > 90) & (strip[:, :, 1] < 200) & (strip[:, :, 0] < 90)).sum())
        me = dict(x=cx / w, y=cy / h + ME_FEET_DY, rx=RX * ME_BAR_W, ry=RY * ME_BAR_W * w / h, bar_x=cx / w, bar_y=cy / h, ammo=ammo / (u * u))
        # eigene Balken haben unten rote/blaue Teile (Munition, Super) – das sind keine Gegner/Mitspieler
        near = lambda e: abs(e['bar_x'] - me['bar_x']) < .05 and 0 < e['bar_y'] - me['bar_y'] < .09
        enemies = [e for e in enemies if not near(e)]
        mates = [e for e in mates if not near(e)]

    def merge(items):                                        # ein Balken, der in zwei Stücke zerfiel / Farbteile im Körper darunter
        out = []
        for e in sorted(items, key=lambda e: e['bar_y']):    # oberster zuerst: der echte Balken sitzt über der Figur
            if any(abs(e['bar_x'] - o['bar_x']) < .04 and 0 <= e['bar_y'] - o['bar_y'] < .08 for o in out):
                continue
            out.append(e)
        return sorted(out, key=lambda e: e['bar_x'])

    mates, enemies = merge(mates), merge(enemies)
    hsv_ = hsv if hsv is not None else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for kind, lst in ((('mates', mates), ('enemies', enemies)) if USE_RING_ONLY else ()):         # Figuren ohne lesbaren Balken über ihren Bodenring ergänzen
        for c in _ring_candidates(hsv_, kind, w, h):
            if any(abs(c['x'] - f['x']) < .06 and abs(c['y'] - f['y']) < .09 for f in lst):
                continue
            if me and abs(c['x'] - me['x']) < .06 and abs(c['y'] - me['y']) < .09:
                continue
            lst.append(c)
    return dict(me=me, mates=mates, enemies=enemies, green_frac=green_frac)


# Farben der Bodenringe unter den Figuren (HSV, OpenCV: H 0..180). Ring = tatsächliche Trefferfläche.
RING_ASPECT = 0.66                # Ringhöhe / Ringbreite (am Spiel gemessen)
RING_HSV = {'me': ((52, 120, 148), (66, 200, 255)), 'mates': ((84, 100, 140), (100, 215, 255))}
AMMO_MIN = 20.0                   # orange Pixel (auf 2000 px Breite bezogen) unter dem eigenen Namen für den Kampfstart
HOLD_S = 0.35                     # verlorene Mitspieler/Gegner so lange unverändert weiter anzeigen (Bilder ohne Balken)
DEAD_CLEAR_S = 1.0                # so lange ohne eigene Figur -> alle Gedächtnisspuren löschen
MEMORY_S = 2.0                    # Gegner, die aus dem Blick geraten sind: so lange mit hochgerechneter Position merken (stale=True)
PREDICT_S = 1.0                   # Hochrechnung der Bewegung höchstens so weit
MAX_V = .6                        # größte angenommene Geschwindigkeit (Bruchteile der Bildbreite je Sekunde)
CONFIRM_HITS = 3                  # so oft (oder 2x über CONFIRM_S) muss eine Figur gesehen werden, bevor sie erscheint
CONFIRM_S = .12
RING_HITS = 4                     # reine Ring-Figuren brauchen mehr Bestätigungen als Balken-Figuren
SMOOTH = 0.65                     # Anteil der neuen Messung bei der Glättung
KEYS = ('x', 'y', 'rx', 'ry', 'bar_x', 'bar_y')


def _ring_mask(win, kind):
    if kind == 'enemies':
        return cv2.inRange(win, (0, 120, 185), (14, 255, 255)) | cv2.inRange(win, (172, 120, 185), (180, 255, 255))
    lo, hi = RING_HSV[kind]
    return cv2.inRange(win, lo, hi)


def snap_ring(hsv, kind, fig, grow=1.0):
    """Verfeinert Mittelpunkt und Oval einer Figur am farbigen Bodenring in der Nähe der erwarteten Standfläche.
    Gibt eine neue Figur zurück oder None (dann gilt die Schätzung aus dem Lebensbalken)."""
    h, w = hsv.shape[:2]
    fx, fy, rxp, ryp = fig['x'] * w, fig['y'] * h, fig['rx'] * w, fig['ry'] * h
    x0, x1 = int(max(0, fx - 1.7 * rxp * grow)), int(min(w, fx + 1.7 * rxp * grow))
    y0, y1 = int(max(0, fy - 2.0 * ryp * grow)), int(min(h, fy + 1.8 * ryp * grow))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    m = cv2.morphologyEx(_ring_mask(hsv[y0:y1, x0:x1], kind), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bw < 1.1 * rxp or bw > 2.9 * rxp or bh < 0.7 * ryp or a < 0.5 * ryp * rxp:   # Breite ≈ Ringdurchmesser, genug Fläche
            continue
        if abs(x0 + x + bw / 2 - fx) > 1.2 * rxp * grow:
            continue
        if best is None or a > best[4]:
            best = (x, y, bw, bh, a)
    if best is None:
        return None
    x, y, bw, bh, _ = best
    rx_n = bw / 2
    ry_n = RING_ASPECT * rx_n
    cx, cy = x0 + x + bw / 2, y0 + y + bh - ry_n                 # unterer Ringrand ist sichtbar, der obere oft vom Körper verdeckt
    if abs(cy - fy) > 2.0 * ryp * grow:
        return None
    out = dict(fig)
    out.update(x=cx / w, y=cy / h, rx=rx_n / w, ry=ry_n / h)
    return out


def _blend(old, new, a=SMOOTH):
    for k in KEYS:
        old[k] = a * new[k] + (1 - a) * old[k]


class Tracker:
    """Mit Gedächtnis: Kampfmodus (eigener Name 2x hintereinander an, 4 s weg = aus), Bodenringe als genauere Position,
    Zuordnung der Figuren von Bild zu Bild, Glättung, kurzes Halten bei Aussetzern, Obergrenzen 2 Mitspieler / 3 Gegner."""

    def __init__(self, hold_s=4.0):
        self.hold_s = hold_s
        self.hsv = None
        self.reset()

    def reset(self):
        self.streak, self.last_me, self.battle = 0, -1e9, False
        self.me = None
        self.me_seen = -1e9
        self.tracks = {'mates': [], 'enemies': []}

    def _update_me(self, fig, now):
        if self.me is None or now - self.me_seen > 1.5:
            self.me = dict(fig)
        else:
            _blend(self.me, fig, .7)
        self.me_seen = now

    def _assoc(self, kind, dets, now, w, h, cap):
        tracks = self.tracks[kind]
        taken = set()
        for d in dets:
            ring_only = d.get('ring_only', False)
            d = snap_ring(self.hsv, kind, d) or d
            gate = max(.08 * w, 3 * d['rx'] * w)
            best, bd = None, 1e18
            for j, t in enumerate(tracks):
                if j in taken:
                    continue
                age = now - t['seen']
                px, py = t['x'] + t.get('vx', 0) * min(age, PREDICT_S), t['y'] + t.get('vy', 0) * min(age, PREDICT_S)    # an der erwarteten Stelle suchen
                dist = math.hypot((px - d['x']) * w, (py - d['y']) * h)
                if dist < gate and dist < bd:
                    best, bd = j, dist
            if best is None:
                tracks.append(dict(d, seen=now, first=now, hits=1, vx=0.0, vy=0.0, ring_only=ring_only))
                taken.add(len(tracks) - 1)
            else:
                t = tracks[best]
                dt = now - t['seen']
                if .02 < dt < 1.0:                                   # Geschwindigkeit glätten (Bruchteile/s)
                    t['vx'] = max(-MAX_V, min(MAX_V, .5 * t.get('vx', 0) + .5 * (d['x'] - t['x']) / dt))
                    t['vy'] = max(-MAX_V, min(MAX_V, .5 * t.get('vy', 0) + .5 * (d['y'] - t['y']) / dt))
                _blend(t, d)
                t['seen'], t['hits'] = now, t['hits'] + 1
                t['ring_only'] = t.get('ring_only', False) and ring_only      # sobald ein Balken gesehen wurde, ist es eine normale Figur
                taken.add(best)
        keep = MEMORY_S if kind == 'enemies' else HOLD_S
        tracks[:] = [t for t in tracks if now - t['seen'] <= keep]
        fresh, stale = [], []
        for t in tracks:
            age = now - t['seen']
            need = RING_HITS if t.get('ring_only') else CONFIRM_HITS
            confirmed = t['hits'] >= need or (not t.get('ring_only') and t['hits'] >= 2 and t['seen'] - t.get('first', t['seen']) >= CONFIRM_S)     # erst anzeigen, wenn mehrfach gesehen (kein Aufblitzen für ein Bild)
            if age <= HOLD_S and confirmed:
                fresh.append(t)
            elif age > HOLD_S and t['hits'] >= 4 and not t.get('ring_only'):
                stale.append(t)
        fresh.sort(key=lambda t: (min(t['hits'], 20), t['seen'] == now), reverse=True)     # eingespielte Figuren vor neuen (ein Phantom darf keinen Platz stehlen)
        stale.sort(key=lambda t: t['seen'], reverse=True)
        out = [{k: t[k] for k in KEYS} for t in fresh[:cap]]
        for t in stale[:max(0, cap - len(out))]:
            k = min(now - t['seen'], PREDICT_S)
            f = {kk: t[kk] for kk in KEYS}
            for a_, b_ in (('x', 'vx'), ('bar_x', 'vx')):
                f[a_] = min(1.0, max(0.0, f[a_] + t.get('vx', 0) * k))
            for a_, b_ in (('y', 'vy'), ('bar_y', 'vy')):
                f[a_] = min(1.0, max(0.0, f[a_] + t.get('vy', 0) * k))
            f['stale'] = True
            out.append(f)
        return out

    def update(self, img, now):
        h, w = img.shape[:2]
        self.hsv = hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        det = detect(img, hsv)
        if det['green_frac'] > GREEN_MAX:                       # grünes Belohnungsbild: sofort kein Kampf mehr (nicht erst nach `hold_s`)
            self.streak, self.battle = 0, False
        if det['me'] and (self.battle or det['me']['ammo'] >= AMMO_MIN):   # Kampfstart: Name UND orange Munitionsbalken darunter (Menü-Bilder fängt die Bildschirmerkennung in viewer.classify_screen ab)
            self.streak += 1
            self.last_me = now
        elif det['me'] and self.battle:
            self.last_me = now
        else:
            self.streak = 0
        if self.streak >= 2:
            self.battle = True
        elif self.battle and now - self.last_me > self.hold_s:
            self.battle = False
        res = dict(me=None, mates=[], enemies=[], battle=self.battle)
        if not self.battle:
            self.me, self.tracks = None, {'mates': [], 'enemies': []}
            return res
        if det['me']:                                           # Name gefunden -> am Ring verfeinern
            self._update_me(snap_ring(hsv, 'me', det['me']) or det['me'], now)
        elif self.me is not None and now - self.me_seen < 1.5:   # Name verdeckt -> Ring um die letzte Position suchen
            s = snap_ring(hsv, 'me', self.me, 1.4)
            if s:
                self._update_me(s, now)
        res['me'] = {k: self.me[k] for k in KEYS} if self.me is not None and now - self.me_seen < .6 else None
        if now - self.me_seen > DEAD_CLEAR_S:                   # Figur lange weg (tot, Respawn-Anzeige): keine Geister aus dem Gedächtnis zeigen
            self.tracks = {'mates': [], 'enemies': []}
        res['mates'] = self._assoc('mates', det['mates'], now, w, h, 2)
        res['enemies'] = self._assoc('enemies', det['enemies'], now, w, h, 3)
        return res


def track(img):
    """Ohne Gedächtnis (für Tests mit Einzelbildern)."""
    res = detect(img)
    res['battle'] = bool(res['me'])
    return res


COLORS = {'me': (0, 255, 0), 'mates': (255, 160, 0), 'enemies': (0, 0, 255)}        # BGR
LABELS = {'me': 'ICH', 'mates': 'TEAM', 'enemies': 'GEGNER'}


def figures(result):
    """[(art, figur), …] für Anzeige."""
    out = [('me', result['me'])] if result.get('me') else []
    out += [('mates', f) for f in result.get('mates', [])]
    out += [('enemies', f) for f in result.get('enemies', [])]
    return out


def draw(img, result, ms=None):
    """Zeichnet Mittelpunkte und ovale Trefferflächen ins Bild (für Tests)."""
    h, w = img.shape[:2]
    out = img.copy()
    for kind, f in figures(result):
        col = COLORS[kind]
        c = (int(f['x'] * w), int(f['y'] * h))
        cv2.ellipse(out, c, (int(f['rx'] * w), int(f['ry'] * h)), 0, 0, 360, col, 2)
        cv2.circle(out, c, 4, col, -1)
        cv2.putText(out, LABELS[kind], (c[0] - 22, c[1] + int(f['ry'] * h) + 14), cv2.FONT_HERSHEY_SIMPLEX, .45, col, 1)
    if ms is not None:
        cv2.putText(out, f'{ms:.1f} ms  Gegner={len(result["enemies"])} Team={len(result["mates"])} '
                         f'ich={"ja" if result["me"] else "nein"}', (16, 32), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
    return out
