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

import scene

REF_W = 2000.0                    # Bezugsbreite für alle Maße unten

# Lage/Größe der Standfläche relativ zum Lebensbalken (am Spiel gemessen; bw = Balkenbreite in Pixeln)
FEET_DY = 1.32                    # Standfläche liegt so viele Balkenbreiten unter der Balkenmitte
RX = 0.62                         # Halbachsen der Trefferfläche in Balkenbreiten
RY = 0.42
BAR_MIN_W = 0.036                 # kleinste Balkenbreite (Bruchteil der Bildbreite) – schützt bei fast leeren Balken
BAR_MAX_W = 0.050                 # breiter als das ist kein Balken: Verlängerung lief in den dunklen Körper -> Normbreite
BAR_STD_W = 0.042                 # Normbreite eines vollen Gegner-/Mitspielerbalkens
SHORT_BAR_MIN_W = 0.030           # almost empty bar: coloured fill + dark empty part must span at least this (fraction of the width)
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


def _figure(w, h, cx_px, cy_px, bw_px, ev=None):
    """Mittelpunkt (Standfläche) und Oval aus Balkenmitte und Balkenbreite. ev = Belege aus _bars (hp, num, name, q)."""
    bw_px = min(max(bw_px, .8 * BAR_STD_W * w), 1.12 * BAR_STD_W * w)       # Balken sind fast gleich breit; Ausreißer = Messfehler
    fy = cy_px + FEET_DY * bw_px
    f = dict(x=cx_px / w, y=fy / h, rx=RX * bw_px / w, ry=RY * bw_px / h, bar_x=cx_px / w, bar_y=cy_px / h)
    if ev:
        f.update(ev)
    return f


# ---- Belege, dass ein Balken zu einer Figur gehört (Phase 1) ---------------------------------------------------------
# Über dem Lebensbalken einer Figur stehen zwei weiße Textzeilen mit dunklem Rand: direkt darüber die Lebenszahl, darüber der Name.
# Beschworene Objekte (Geschütze, Bären, Sirius-Schatten …) haben nur die Zahl, Kulisse/Bedienelemente meist keine von beiden.
# Gemessen an tests/labels/burst_detections.json (Bezugs-Pixel eines 2000 px breiten Bildes, relativ zur Balkenmitte):
#   Zahlenband -22..-8: Figuren/Objekte >= 33 Textpunkte, Fehltreffer meist 0;  Namensband -46..-26: Spieler meist >= 5, Objekte <= 1.
NUM_BAND, NAME_BAND = (-22, -8), (-46, -26)
NUM_MIN, NAME_MIN = 25, 5
TEXT_MAX = 260                    # mehr 'Text' über einem Balken: Schriftzug/Menü (BRAWLBALL-Vorspann), keine Figur
HUD_ZONES = ((.147, .783, .085), (.854, .657, .075), (.811, .889, .04), (.738, .753, .04), (.678, .886, .04))   # (x, y, Radius in Bildbreiten): Joysticks, Knöpfe


def _text_bands(hsv, cx, cy, u):
    """Textpunkte (hell, wenig gesättigt, direkt neben dunklem Rand) im Zahlen- und im Namensband über der Balkenmitte -> (zahl, name),
    auf Bezugs-Pixel normiert. Heller Hintergrund (Sprechblasen, Effekte) zählt nicht: ihm fehlt der dunkle Schriftrand."""
    h, w = hsv.shape[:2]
    half = int(.6 * BAR_STD_W * w)
    y0, y1 = max(0, int(cy - 50 * u)), max(0, int(cy - 6 * u))
    x0, x1 = max(0, int(cx - half)), min(w, int(cx + half))
    if y1 - y0 < 4 or x1 - x0 < 4:
        return 0, 0
    reg = hsv[y0:y1, x0:x1]
    bright = ((reg[:, :, 2] >= 195) & (reg[:, :, 1] <= 120)).astype(np.uint8)
    dark = (reg[:, :, 2] < 90).astype(np.uint8)
    k = max(3, int(4 * u)) | 1
    text = bright & cv2.dilate(dark, np.ones((k, k), np.uint8))
    ys = (np.arange(y0, y1) - cy) / u
    band = lambda lo, hi: float(text[(ys >= lo) & (ys < hi)].sum()) / (u * u)
    return band(*NUM_BAND), band(*NAME_BAND)


SHIELD_RIM_MIN = .45              # Anteil des Kreises (r ~ 38-54 px bei 1448 Breite), der weiß leuchtet: Schutzblase nach dem Wiedereinstieg
                                  # (gemessen: mit Blase 0,62-0,69, ohne 0,12-0,25)


def spawn_shield(hsv, f, w, h):
    """Weiße, halbtransparente Schutzblase um eine Figur (frisch wiederbelebt, unverwundbar)? Prüft weiße Pixel auf Kreisen um den Körper."""
    k = w / 1448.0
    cx, cy = f['x'] * w, (f['y'] - .045) * h
    best = 0.0
    angs = np.linspace(0, 2 * math.pi, 64, endpoint=False)
    for r in (38, 42, 46, 50, 54):
        xs = (cx + r * k * np.cos(angs)).astype(int)
        ys = (cy + r * k * .8 * np.sin(angs)).astype(int)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if ok.sum() < 32:
            continue
        p = hsv[ys[ok], xs[ok]]
        wm = (p[:, 1] < 80) & (p[:, 2] > 190)
        cov = np.zeros(16, bool)
        cov[(np.arange(64)[ok] * 16 // 64)[wm]] = True
        best = max(best, float(cov.mean()))
    return best >= SHIELD_RIM_MIN


def _evidence(hsv, w, h, x, x1, x2, bw_fill, y, bh, dark, u):
    """Belege für einen Balken: hp (Füllstand 0..1), num/name (Textzeilen darüber), q (Güte 0..1)."""
    cx, cy = (x1 + x2) / 2, y + bh / 2
    total = x2 - x1
    hp = float(min(1.0, max(0.0, (x + bw_fill - x1) / float(total)))) if total > 0 else None
    tn, tm = _text_bands(hsv, cx, cy, u) if hsv is not None else (0, 0)
    num, name = tn >= NUM_MIN, tm >= NAME_MIN
    q = .2 + (.45 if num else 0) + (.25 if name else 0) + (.1 if dark >= .6 else 0)
    if tn > TEXT_MAX:
        q = min(q, .25)
    fx, fy = cx / w, cy / h
    if any(math.hypot(fx - zx, (fy - zy) * h / w) < zr for zx, zy, zr in HUD_ZONES):
        q *= .5                                                   # Bedienelemente: dort entstehen die meisten Fehltreffer
    return dict(hp=hp, num=bool(num), name=bool(name), q=round(q, 3))


def _bars(img, mask, u, min_avg_dark=.4, white=None, hsv=None, info=None):
    """Alle Lebensbalken einer Farbe: Liste von (x1, x2, y, hoehe) in Pixeln. info=[] sammelt je Balken die Belege (_evidence)."""
    h, w = img.shape[:2]
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((max(2, int(3 * u)), max(3, int(5 * u))), np.uint8))
    found = []
    comps = [(c, False) for c in _components(mask, 14 * u, 170 * u, 4 * u, 20 * u, 3.0, .35)]
    seen = {c for c, _s in comps}
    # almost empty bars (< ~35 % health): the coloured fill is short and not 3x wider than tall -> second pass, accepted only below
    # with the dark empty part reaching a normal bar width AND the health number above (sim/visual_loop found these players missing)
    comps += [(c, True) for c in _components(mask, 4 * u, 30 * u, 4 * u, 12 * u, .5, .5) if c not in seen]
    for (x, y, bw, bh), short in comps:
        if y > .92 * h:                                          # ganz unten: Büsche/Kulisse neben dem 'Verl.'-Knopf (der selbst weiße Schrift hat)
            continue
        if y < .25 * h and (x < .20 * w or x > .80 * w):         # Porträts (mit blauem/rotem Rahmen und Namen darunter) / Spielstand in den oberen Ecken
            continue
        o = max(1, int(1.5 * u))
        up = img[max(0, y - 2 * o):max(1, y - o + 1), x:x + bw].max(axis=2)
        dn = img[min(h - 1, y + bh + o - 1):min(h, y + bh + 2 * o), x:x + bw].max(axis=2)
        left = img[y:y + bh, max(0, x - 2 * o):max(1, x - o + 1)].max(axis=2)
        # echter Balken: dunkler Rand oben/unten/links (durch die Videokompression unscharf -> Mittelwert)
        dark = ((up < 140).mean() + (dn < 140).mean() + (left < 150).mean()) / 3
        if dark < min_avg_dark:
            continue
        # Balken nach rechts bis zum dunklen Rand verlängern (bei halber Gesundheit ist nur die linke Hälfte gefüllt)
        ym = min(h - 1, y + bh // 2)
        row = img[ym, :, :]
        x2, limit = x + bw, min(w - 1, int(x + 150 * u))
        while x2 < limit and (row[x2].max() < 120):
            x2 += 1
        x1 = max(0, x - int(2 * u))
        overshoot = x2 - x1 > BAR_MAX_W * w
        if short and (white is None or x2 - x1 < SHORT_BAR_MIN_W * w):
            continue                                             # the empty (dark) part must make it a full-length bar
        if overshoot:
            x2 = x1 + int(BAR_STD_W * w)
        if white is not None:                                    # über jedem echten Balken steht die Lebenszahl (weiß mit dunklem Rand)
            y0, y1 = max(0, int(y - 30 * u)), max(0, int(y - 2 * u))
            lab = int(white[y0:y1, x1:min(w, x2)].sum())
            if lab < LABEL_MIN_WHITE * (2 if short and overshoot else 1):
                continue
        ev = _evidence(hsv, w, h, x, x1, x2, bw, y, bh, dark, u) if (info is not None or short) else None
        if short and ev is not None and hsv is not None and not ev['num']:
            continue                                             # short fill without a health number above: not a bar
        found.append((x1, x2, y, bh))
        if info is not None:
            info.append(ev)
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
    enemies, info = [], []
    for (x1, x2, y, bh), ev in zip(_bars(img, red, u, white=white, hsv=hsv_all, info=info), info):
        bw = max(x2 - x1, BAR_MIN_W * w)
        enemies.append(_figure(w, h, (x1 + x2) / 2, y + bh / 2, bw, ev))

    # ---- Mitspieler: blauer/cyanfarbener Balken ---------------------------------------------
    blue = ((b > 200) & (g > 120) & (g < 225) & (r < 110) & (b - r > 120)).astype(np.uint8) * 255
    blue |= cv2.inRange(hsv_all, (84, 100, 140), (100, 215, 255))   # blassere Cyan-Töne (Mitspieler)
    mates, info = [], []
    for (x1, x2, y, bh), ev in zip(_bars(img, blue, u, .5, white=white, hsv=hsv_all, info=info), info):
        bw = max(x2 - x1, BAR_MIN_W * w)
        mates.append(_figure(w, h, (x1 + x2) / 2, y + bh / 2, bw, ev))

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
        ammo = int(((strip[:, :, 2] > 190) & (strip[:, :, 1] > 90) & (strip[:, :, 1] < AMMO_G_MAX) & (strip[:, :, 0] < 90)).sum())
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
# Pierce's ammo segments are yellow-gold (G 205..240), other brawlers' orange (G 120..200): the old G<200 limit made Pierce's
# ammo count 5-10x too small, so the battle start flickered / never fired for him.
AMMO_G_MAX = 250
ME_START_Y = (.15, .93)            # a battle may only start with our feet inside this screen band (live: the match-intro card 'Gohro'
                                  # gave feet at y=1.04 and the bot started steering 5 s before kick-off -> ignored touch, no movement)
MODEL_START_CONF = .75            # vision-model confidence for 'me' that may start a battle without the classic ammo evidence
MODEL_START_FRAMES = 4            # ... in this many frames in a row (menu vetoes in perception still apply)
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

    def update(self, img, now, hsv=None, cam=None, bushes=None, det=None):
        """cam = Summe der Hintergrundverschiebung (motion.MotionEstimator.total, Bildpunkte), bushes = Buschmaske (scene.find_bushes);
        beide nutzt nur WorldTracker. det = fertige Detektionen (z. B. vom Erkennungsmodell, perception.hybrid_detect) statt detect()."""
        h, w = img.shape[:2]
        self.hsv = hsv = hsv if hsv is not None else cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        self.cam = (0.0, 0.0) if cam is None else (float(cam[0]), float(cam[1]))
        self.bushes = bushes
        det = det if det is not None else detect(img, hsv)
        if det['green_frac'] > GREEN_MAX:                       # grünes Belohnungsbild: sofort kein Kampf mehr (nicht erst nach `hold_s`)
            self.streak, self.battle = 0, False
        on_field = bool(det['me']) and ME_START_Y[0] <= det['me']['y'] <= ME_START_Y[1]     # intro cards put 'our name' near the bottom edge
        hp_ok = on_field and scene.me_hp(hsv, det['me'], w, h) is not None
        classic_ok = bool(det['me']) and det['me'].get('ammo', 0) >= AMMO_MIN and hp_ok
        # second way in: the vision model is sure it sees OUR brawler and the green health bar is readable, for several frames in a row
        # (live: Pierce's name outline / ammo colours made the classic evidence flicker and the match was not recognised for ~40 s)
        model_ok = bool(det['me']) and float(det['me'].get('conf') or 0) >= MODEL_START_CONF and hp_ok
        self.mstreak = getattr(self, 'mstreak', 0) + 1 if (model_ok and not self.battle) else 0
        start_ok = self.battle or classic_ok or (model_ok and self.mstreak >= MODEL_START_FRAMES)
        if det['me'] and start_ok:   # Kampfstart: Name, orange Munitionsbalken UND lesbarer grüner Lebensbalken (die grüne 'GRATIS'-Tafel im Hauptmenü hat keinen)
            self.streak += 2 if (model_ok and not classic_ok and not self.battle) else 1
            self.last_me = now
        elif det['me'] and self.battle and (scene.me_hp(hsv, det['me'], w, h) is not None or snap_ring(hsv, 'me', det['me']) is not None):
            self.last_me = now                                  # im Kampf zählt eine Sichtung nur mit Lebensbalken oder Bodenring (Ergebnisbild: grüne Figurenteile)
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
        self._finish(res, now, w, h)
        return res

    def _finish(self, res, now, w, h):
        """Erweiterungspunkt (WorldTracker): eigene Bewegung, beschworene Objekte."""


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


# ==== Phase 1: Verfolgung in Weltkoordinaten ===========================================================================
# Die Kamera folgt dem Spieler. Bildpositionen enthalten darum die Eigenbewegung; Geschwindigkeiten und Hochrechnungen im Bild sind
# falsch, sobald der Spieler läuft. WorldTracker rechnet jede Messung in Weltpunkte um (Bildpunkt minus Summe der Hintergrund-
# verschiebung aus motion.py), verfolgt dort mit einem Kalman-Filter (Ort + Geschwindigkeit), ordnet Messungen optimal zu (kleinste
# Gesamtentfernung statt 'wer zuerst kommt') und bewertet jede Spur nach ihren Belegen (Lebenszahl, Name, Rand – siehe _evidence):
#   - eine Spur erscheint erst, wenn sie mehrfach gesehen wurde UND über der Hälfte ihrer Sichtungen eine Lebenszahl hatte;
#   - Spuren ohne Namen (Geschütze, Bären, Schatten) werden als beschworene Objekte geführt ('spawns'), nicht als Spieler;
#   - Spuren, die auf dem Bild still stehen, während die Kamera sich bewegt, sind Bedienelemente/Anzeigen (kein Weltobjekt) -> verworfen;
#   - wer in einem Busch verschwindet, wird länger gemerkt (dort steht er meistens noch).
ACC_SD = 1400.0                   # Beschleunigungs-Rauschen (Bildpunkte/s² bei 1448 Breite): Figuren wechseln die Richtung sofort
MEAS_SD = 5.0                     # Messfehler der Position (Bildpunkte bei 1448 Breite)
GATE_PX = 60.0                    # Grundradius für die Zuordnung (Bildpunkte bei 1448 Breite) ...
GATE_V = 320.0                    # ... plus so viel je Sekunde ohne Sichtung (höchstens 1 s)
Q_MIN = .42                       # mittlere Güte, ab der eine Spur angezeigt wird
NUM_FRAC_MIN = .5                 # Anteil der Sichtungen mit Lebenszahl
SPAWN_OBS, SPAWN_NAME_FRAC = 6, .15     # so viele Sichtungen, davon höchstens dieser Anteil mit Namen -> beschworenes Objekt
SPAWN_EARLY = 4                   # eigene Objekte (Mitspieler-Farbe): schon nach so vielen Sichtungen ganz ohne Namen
HYST_Q, HYST_NUM = .1, .15        # eine angezeigte Spur verschwindet erst, wenn Güte/Zahlenanteil um so viel unter die Schwelle fallen
HUD_CAM_PX, HUD_STILL_PX, HUD_HITS = 100.0, 7.0, 25   # Kamera so weit bewegt, Bildposition höchstens so weit, so oft gesehen -> Bedienelement
HUD_NAME_FRAC = .3                # ... und kaum Namen darüber (ein Mitspieler, der neben mir herläuft, hat einen Namen)
HUD_SPOT_PX = 14.0                # Messungen so nah an einer erkannten Bedienelement-Stelle werden für den Rest des Kampfs ignoriert
BUSH_MEMORY_S = {'enemies': 4.0, 'mates': 1.5}         # Gedächtnis für Figuren, die im Busch verschwanden
MATE_MEMORY_S = 1.5               # live gemessen: Mitspieler bekamen nach kurzem Aussetzer neue ids (M74 -> M83 -> M87)
DEATH_HP = .22                    # last seen with at most this much health and then gone (not in a bush, not at the edge) = taken down
DEATH_EDGE = .06
STALE_TAU = .45                   # Hochrechnung verlorener Figuren: Geschwindigkeit klingt mit dieser Zeitkonstante ab (sie bleiben stehen)
DUP_PX = 22.0                     # zwei bestätigte Spuren näher als das: eine davon ist ein Doppel


class _KF:
    """Kalman-Filter mit konstanter Geschwindigkeit in Weltpunkten: Zustand (x, y, vx, vy)."""

    def __init__(self, x, y, pos_sd, vel_sd=200.0):
        self.s = np.array([x, y, 0.0, 0.0])
        self.P = np.diag([pos_sd ** 2, pos_sd ** 2, vel_sd ** 2, vel_sd ** 2])

    def predict(self, dt, acc_sd):
        if dt <= 0:
            return
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        g = np.array([.5 * dt * dt, .5 * dt * dt, dt, dt])
        Q = np.zeros((4, 4))
        for i, j in ((0, 0), (0, 2), (2, 0), (2, 2)):
            Q[i, j] = g[i] * g[j]
        for i, j in ((1, 1), (1, 3), (3, 1), (3, 3)):
            Q[i, j] = g[i] * g[j]
        self.s = F @ self.s
        self.P = F @ self.P @ F.T + Q * acc_sd ** 2

    def update(self, x, y, meas_sd):
        Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0.0]])
        S = Hm @ self.P @ Hm.T + np.eye(2) * meas_sd ** 2
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.s = self.s + K @ (np.array([x, y]) - Hm @ self.s)
        self.P = (np.eye(4) - K @ Hm) @ self.P


def assign(cost, gate):
    """Optimale Zuordnung (kleinste Summe) für kleine Matrizen: cost[i][j] = Entfernung Messung i -> Spur j, gate[i][j] = erlaubt?
    -> dict(i -> j). Messungen ohne erlaubte Spur bleiben frei. Bis 7 Messungen exakt (Suche), darüber gierig."""
    n = len(cost)
    m = len(cost[0]) if n else 0
    if not n or not m:
        return {}
    if n > 7 or m > 9:
        pairs = sorted((cost[i][j], i, j) for i in range(n) for j in range(m) if gate[i][j])
        out, used = {}, set()
        for _c, i, j in pairs:
            if i not in out and j not in used:
                out[i] = j
                used.add(j)
        return out
    best = [(-1, 0.0), None]                                   # (Anzahl Paare, -Kosten), Zuordnung

    def rec(i, used, cur, n_pairs, total):
        if i == n:
            key = (n_pairs, -total)
            if best[1] is None or key > best[0]:
                best[0], best[1] = key, dict(cur)
            return
        rec(i + 1, used, cur, n_pairs, total)                  # Messung i bleibt frei
        for j in range(m):
            if j not in used and gate[i][j]:
                used.add(j)
                cur[i] = j
                rec(i + 1, used, cur, n_pairs + 1, total + cost[i][j])
                del cur[i]
                used.discard(j)

    rec(0, set(), {}, 0, 0.0)
    return best[1] or {}


class WorldTracker(Tracker):
    """Tracker mit Weltkoordinaten, Kalman-Filter, optimaler Zuordnung und Belegen (siehe Abschnitt oben). Ausgabe wie Tracker
    (Bruchteile des aktuellen Bildes), zusätzlich je Figur: vx, vy (echte Geschwindigkeit in Bildbreiten/-höhen je Sekunde), hp (Füllstand
    des Balkens), conf (Güte), id, in_bush; res['spawns'] = beschworene Objekte {'mates': [...], 'enemies': [...]}, res['me'] mit vx, vy."""

    def reset(self):
        super().reset()
        self._next_id = 1
        self._me_kf, self._me_t = None, None
        self.dropped = dict(hud=0, dup=0)
        self.hud_spots = []                                    # Bildstellen, die als Bedienelement erkannt wurden (gelten für den ganzen Kampf)
        self.deaths = []                                       # (kind, t_last_seen, id): players that vanished with an almost empty bar

    # -- Umrechnung Bild <-> Welt (Bildpunkte) --
    def _to_world(self, f, w, h):
        return f['x'] * w - self.cam[0], f['y'] * h - self.cam[1]

    def _to_screen(self, wx, wy, w, h):
        return (wx + self.cam[0]) / w, (wy + self.cam[1]) / h

    def _assoc(self, kind, dets, now, w, h, cap):
        k = w / 1448.0
        tracks = self.tracks[kind]
        for t in tracks:                                       # alle Spuren auf 'jetzt' vorhersagen
            t['kf'].predict(now - t['t_pred'], ACC_SD * k)
            t['t_pred'] = now
        dets = [d for d in dets if not any(math.hypot(d['x'] * w - sx, d['y'] * h - sy) < HUD_SPOT_PX * k for sx, sy in self.hud_spots)]
        dets = [snap_ring(self.hsv, kind, d) or d for d in dets]
        wpos = [self._to_world(d, w, h) for d in dets]
        cost = [[math.hypot(wx - t['kf'].s[0], wy - t['kf'].s[1]) for t in tracks] for wx, wy in wpos]
        gate = [[cost[i][j] < (max(GATE_PX * k, 2.5 * d['rx'] * w) + GATE_V * k * min(now - t['seen'], 1.0)) for j, t in enumerate(tracks)]
                for i, d in enumerate(dets)]
        pairs = assign(cost, gate)
        for i, d in enumerate(dets):
            q = d.get('q', .6)
            if i in pairs:
                t = tracks[pairs[i]]
                t['kf'].update(wpos[i][0], wpos[i][1], MEAS_SD * k)
                t['seen'], t['hits'] = now, t['hits'] + 1
                n = min(t['hits'], 12)                          # gleitender Mittelwert über die letzten ~12 Sichtungen
                t['q'] += (q - t['q']) / n
                t['num'] += (float(d.get('num', True)) - t['num']) / n
                t['name_n'] += 1 if d.get('name', True) else 0
                if d.get('hp') is not None:
                    t['hp'] = d['hp'] if t.get('hp') is None else .6 * d['hp'] + .4 * t['hp']
                for kk in ('rx', 'ry'):
                    t[kk] = .65 * d[kk] + .35 * t[kk]
                t['bar_dx'], t['bar_dy'] = d['bar_x'] - d['x'], d['bar_y'] - d['y']
                t['scr'] = (d['x'] * w, d['y'] * h)
                if kind == 'enemies':
                    t['shield'] = .5 * t.get('shield', 0.0) + .5 * float(spawn_shield(self.hsv, d, w, h))
            else:
                tracks.append(dict(kf=_KF(wpos[i][0], wpos[i][1], MEAS_SD * k), t_pred=now, seen=now, first=now, hits=1, q=q,
                                   num=float(d.get('num', True)), name_n=1 if d.get('name', True) else 0, hp=d.get('hp'),
                                   rx=d['rx'], ry=d['ry'], bar_dx=d['bar_x'] - d['x'], bar_dy=d['bar_y'] - d['y'],
                                   scr=(d['x'] * w, d['y'] * h), scr0=(d['x'] * w, d['y'] * h), cam0=self.cam, id=self._next_id, hud=False))
                self._next_id += 1
        # Bedienelemente: Kamera bewegt, Bildposition fest
        for t in tracks:
            if t['hud'] or t['hits'] < HUD_HITS:
                continue
            cam_moved = math.hypot(self.cam[0] - t['cam0'][0], self.cam[1] - t['cam0'][1])
            scr_moved = math.hypot(t['scr'][0] - t['scr0'][0], t['scr'][1] - t['scr0'][1])
            if cam_moved > HUD_CAM_PX * k and scr_moved < HUD_STILL_PX * k and t['name_n'] / t['hits'] < HUD_NAME_FRAC:
                t['hud'] = True
                self.dropped['hud'] += 1
                self.hud_spots.append(t['scr'])
        # Gedächtnis: im Busch verschwundene Figuren länger
        keep_default = MEMORY_S if kind == 'enemies' else MATE_MEMORY_S      # Mitspieler: angezeigt nur <= HOLD_S, aber länger für die Wiederzuordnung (gleiche id)
        alive = []
        for t in tracks:
            age = now - t['seen']
            sx, sy = self._to_screen(t['kf'].s[0], t['kf'].s[1], w, h)
            t['in_bush'] = scene_in_bush(self.bushes, sx, sy)
            keep = BUSH_MEMORY_S[kind] if t['in_bush'] else keep_default
            if age <= keep and not t['hud']:
                alive.append(t)
            elif self._died(t, w, h):
                self.deaths = (getattr(self, 'deaths', []) + [(kind, t['seen'], t['id'])])[-20:]
        tracks[:] = alive
        # Ausgabe
        fresh, stale, spawns = [], [], []
        for t in tracks:
            age = now - t['seen']
            obs_ok = t['hits'] >= CONFIRM_HITS or (t['hits'] >= 2 and t['seen'] - t['first'] >= CONFIRM_S)
            lo_q, lo_n = (Q_MIN - HYST_Q, NUM_FRAC_MIN - HYST_NUM) if t.get('shown') else (Q_MIN, NUM_FRAC_MIN)
            if not obs_ok or t['q'] < lo_q or t['num'] < lo_n:
                t['shown'] = False
                continue
            t['shown'] = True
            t['spawn'] = (t['hits'] >= SPAWN_OBS and t['name_n'] / t['hits'] <= SPAWN_NAME_FRAC) or \
                (kind == 'mates' and t['hits'] >= SPAWN_EARLY and t['name_n'] == 0)
            if age <= HOLD_S:
                (spawns if t['spawn'] and kind == 'mates' else fresh).append(t)      # gegnerische Objekte bleiben Gegner (Ziel!), mit spawn=True
            elif kind == 'enemies' and t['hits'] >= 4 and not t['spawn']:
                stale.append(t)
        fresh = self._dedupe(fresh, k)
        fresh.sort(key=lambda t: (not t['spawn'], min(t['hits'], 20), t['q']), reverse=True)     # Spieler vor Objekten
        stale.sort(key=lambda t: t['seen'], reverse=True)
        out = [self._out(t, now, w, h) for t in fresh[:cap]]
        out += [self._out(t, now, w, h, stale=True) for t in stale[:max(0, cap - len(out))]]
        self._spawns[kind] = [self._out(t, now, w, h) for t in spawns]          # nur eigene Objekte (Mitspieler-Farbe)
        return out

    @staticmethod
    def _died(t, w, h):
        """A confirmed player (not a spawned object) that vanished with an almost empty health bar, in the open, away from the screen
        edge -> taken down (out until the respawn, data/game/rules.json respawn.per_mode_s: Brawl Ball 7 s)."""
        if t['hud'] or t.get('spawn') or not t.get('shown') or t.get('in_bush') or t.get('hp') is None or t['hp'] > DEATH_HP:
            return False
        sx, sy = t['scr'][0] / w, t['scr'][1] / h
        return DEATH_EDGE < sx < 1 - DEATH_EDGE and DEATH_EDGE < sy < 1 - DEATH_EDGE

    def _dedupe(self, ts, k):
        out = []
        for t in sorted(ts, key=lambda t: t['hits'], reverse=True):
            if any(math.hypot(t['kf'].s[0] - o['kf'].s[0], t['kf'].s[1] - o['kf'].s[1]) < DUP_PX * k for o in out):
                self.dropped['dup'] += 1
                continue
            out.append(t)
        return out

    def _out(self, t, now, w, h, stale=False):
        wx, wy, vx, vy = (float(v) for v in t['kf'].s)
        if stale:                                              # seit dem letzten Sehen: Geschwindigkeit klingt ab (im Busch: steht)
            age = now - t['seen']
            k = 0.0 if t.get('in_bush') else STALE_TAU * (1 - math.exp(-age / STALE_TAU))
            wx, wy = wx - vx * age + vx * k, wy - vy * age + vy * k        # kf.s ist bis 'jetzt' ungebremst vorhergesagt
        x, y = self._to_screen(wx, wy, w, h)
        x, y = min(1.0, max(0.0, x)), min(1.0, max(0.0, y))
        f = dict(x=x, y=y, rx=t['rx'], ry=t['ry'], bar_x=x + t['bar_dx'], bar_y=y + t['bar_dy'], vx=vx / w, vy=vy / h,
                 hp=t.get('hp'), conf=round(t['q'], 2), id=t['id'], in_bush=bool(t.get('in_bush')), spawn=bool(t.get('spawn')),
                 shield=t.get('shield', 0.0) > .5)
        if stale:
            f['stale'] = True
        return f

    def update(self, img, now, hsv=None, cam=None, bushes=None, det=None):
        self._spawns = {'mates': [], 'enemies': []}
        return super().update(img, now, hsv, cam, bushes, det)

    def _finish(self, res, now, w, h):
        res['spawns'] = self._spawns
        me = res.get('me')
        if not me:
            self._me_kf = None
            return
        k = w / 1448.0
        wx, wy = self._to_world(me, w, h)
        if self._me_kf is None or now - self._me_t > .5:
            self._me_kf = _KF(wx, wy, MEAS_SD * k)
        else:
            self._me_kf.predict(now - self._me_t, ACC_SD * k)
            self._me_kf.update(wx, wy, MEAS_SD * k)
        self._me_t = now
        me['vx'], me['vy'] = float(self._me_kf.s[2]) / w, float(self._me_kf.s[3]) / h


def scene_in_bush(mask, x, y):
    if mask is None:
        return False
    mh, mw = mask.shape[:2]
    cx, cy = int(x * mw), int(y * mh)
    x0, x1, y0, y1 = max(0, cx - 2), min(mw, cx + 3), max(0, cy - 2), min(mh, cy + 3)
    return x0 < x1 and y0 < y1 and bool(mask[y0:y1, x0:x1].any())
