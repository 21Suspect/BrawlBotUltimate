"""Brawl Ball: Mauern (gelbe Blöcke), Tonnen (blau/lila), Ball, Abstände und Sicherheitsfaktor – ohne KI.

Eingabe: aufrechtes BGR-Bild (Querformat). Ausgabe in Bruchteilen des Bildes (x nach rechts, y nach unten).
Abstände werden in Kacheln angegeben (1 Kachel = Breite eines Mauerblocks = TILE_W Bildbreiten).
"""
import math

import cv2
import numpy as np

REF_W = 2000.0
TILE_W = 0.033                   # Breite einer Kachel (Mauerblock-Oberseite) als Bruchteil der Bildbreite
TILE_VY = 0.80                   # senkrechte Stauchung des Bodens durch die schräge Kamera (Kachelhöhe / -breite)

# Sicherheitsfaktor
THREAT_D0 = 5.0                  # Gegner in dieser Entfernung (Kacheln) zählen noch halb
SUPPORT_D0 = 5.0                 # Mitspieler ebenso
MAX_ENEMIES, MAX_MATES = 3, 2
HP_FULL_W = 88.0                  # Länge des vollen grünen Lebensbalkens (auf 2000 px Breite bezogen)


# ---- Gelände -----------------------------------------------------------------------------
def find_walls(img, hsv=None):
    """Gelbe Mauerblöcke -> Liste von Umrissen (Liste von (x, y)-Bruchteilen), Oberseite + Vorderseite."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    top = cv2.inRange(hsv, (16, 120, 170), (23, 203, 255))          # gelbe Blöcke (Tribünen-Orange hat Farbton ≤ 16 / Sättigung > 203)
    top |= cv2.inRange(hsv, (12, 110, 205), (24, 212, 255))          # orange Holzkisten (Oberseite hell, Vorderseite dunkler)
    top |= cv2.inRange(hsv, (116, 20, 215), (128, 115, 255))         # helle lavendelfarbene Steinblöcke
    k = max(3, int(5 * u)) | 1
    top = cv2.morphologyEx(top, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    top = cv2.morphologyEx(top, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(top, connectivity=8)
    keep = np.zeros_like(top)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        edge = y <= 1 or y + bh >= h - 1 or x <= 1 or x + bw >= w - 1
        if bw < 38 * u or (bh < 30 * u and not edge) or bh < 10 * u:
            continue
        if bw > 900 * u or bh > 900 * u:
            continue
        if area / float(bw * bh) < .45:
            continue
        keep[labels == i] = 255
    fh = int(0.55 * TILE_W * w * TILE_VY)                    # Höhe der Vorderseite unter der Oberseite
    shifted = np.zeros_like(keep)
    shifted[fh:] = keep[:h - fh]
    body = cv2.bitwise_or(keep, shifted)
    cnts, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 600 * u * u:
            continue
        c = cv2.approxPolyDP(c, 3 * u, True)[:, 0, :]
        cx = float(c[:, 0].mean()) / w
        cy = float(c[:, 1].mean()) / h
        if cx < .09 or cx > .91:                                      # Strand/Tribüne am Rand, keine Kiste
            continue
        if cy > .66 and (cx > .62 or cx < .22):                        # Bedienelemente (Knöpfe, Joystick), keine Mauer
            continue
        polys.append([(float(px) / w, float(py) / h) for px, py in c])
    return polys


def find_drums(img, hsv=None):
    """Blaue/lila Tonnen -> Liste von dict(x, y, rx, ry) (Standfläche-Mitte und Oval)."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (113, 115, 110), (142, 190, 255))          # blau (Farbton ≈ 118) oder lila (≈ 136); Tribünen sind gesättigter
    k = max(3, int(5 * u)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (24 * u <= bw <= 80 * u and 28 * u <= bh <= 95 * u) or not (.75 <= bh / bw <= 1.9):
            continue
        if (y + bh / 2) / h > .66 and ((x + bw / 2) / w > .62 or (x + bw / 2) / w < .22):    # Joystick/Knöpfe
            continue
        if area / float(bw * bh) < .5:
            continue
        out.append(dict(x=(x + bw / 2) / w, y=(y + bh * .62) / h, rx=bw * .5 / w, ry=bh * .38 / h))
    return out


# ---- Ball ----------------------------------------------------------------------------------
def find_ball(img, hsv=None, prev=None):
    """Ball -> dict(x, y, r) oder None. Dicker schwarzer Rand + schwarze Fünfecke: dunkle Fläche von Ballgröße
    (rund, ~37-59 px bei 1448 Breite) mit hellem, wenig gesättigtem Inneren. Zwei Dunkelschwellen (V<90, V<110),
    großzügige Maße; prev=(x, y) in Bruchteilen bevorzugt Kandidaten nahe der letzten Ballposition."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v, sat = hsv[:, :, 2], hsv[:, :, 1]
    light_px = (v >= 150) & (sat <= 110)
    best, best_score = None, 0.0
    for th in (90, 110):
        n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.inRange(v, 0, th), connectivity=8)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if not (46 * u <= bw <= 90 * u and 46 * u <= bh <= 90 * u) or not (.72 <= bw / bh <= 1.4):
                continue
            fill = area / float(bw * bh)
            if not (.1 <= fill <= .42):                            # Rand + Fünfecke, kein Vollkörper
                continue
            cx, cy, r = x + bw / 2, y + bh / 2, (bw + bh) / 4
            if cy < .21 * h and (cx < .26 * w or cx > .74 * w):      # Spielstand-Symbole oben in den Ecken
                continue
            if cx > .80 * w and cy > .62 * h:                        # Knöpfe unten rechts
                continue
            gy, gx = np.mgrid[y:y + bh, x:x + bw]
            inner = (gx - cx) ** 2 + (gy - cy) ** 2 <= (.8 * r) ** 2
            light = float(light_px[y:y + bh, x:x + bw][inner].mean())
            if light < .28:
                continue
            score = light - abs(fill - .22)
            if prev is not None:
                d = math.hypot((cx / w - prev[0]) * w, (cy / h - prev[1]) * h) / (w * .1)
                score += .35 * max(0.0, 1.0 - d)
            if score > best_score:
                best, best_score = (cx, cy, r), score
    if best is None:
        return None
    return dict(x=best[0] / w, y=best[1] / h, r=best[2] / w)


# ---- Abstände und Sicherheit ----------------------------------------------------------------
def tiles(a, b, w, h):
    """Abstand zweier Punkte (Bruchteile) in Kacheln."""
    dx = (a['x'] - b['x']) * w / (TILE_W * w)
    dy = (a['y'] - b['y']) * h / (TILE_W * w * TILE_VY)
    return math.hypot(dx, dy)


def distances(res, w, h):
    """Abstände vom Spieler zu Mitspielern, Gegnern und Ball (Kacheln). Leer, wenn der Spieler fehlt."""
    me = res.get('me')
    out = dict(mates=[], enemies=[], ball=None)
    if not me:
        return out
    out['mates'] = [tiles(me, f, w, h) for f in res['mates']]
    out['enemies'] = [tiles(me, f, w, h) for f in res['enemies']]
    if res.get('ball'):
        out['ball'] = tiles(me, res['ball'], w, h)
    return out


def me_hp(hsv, me, w, h):
    """Lebensanteil des Spielers 0..1 aus dem grünen Balken unter dem Namen (None, wenn nicht lesbar).
    Gefüllt: hell und gesättigt, Farbe wandert mit sinkendem Leben von grün über gelb nach rot; leer: dunkel blauviolett. Messung = zusammenhängende Länge von links."""
    if not me:
        return None
    u = w / REF_W
    cx, cy = int(me['bar_x'] * w), int(me['bar_y'] * h)
    y0, y1 = cy + int(round(31 * u)), cy + int(round(37 * u)) + 1
    x0, x1 = cx - int(round(48 * u)), cx + int(round(48 * u))
    if y0 < 0 or x0 < 0 or y1 > h or x1 > w:
        return None
    win = hsv[y0:y1, x0:x1]
    hue = win[:, :, 0]
    fill = ((hue <= 70) | (hue >= 172)) & (win[:, :, 1] >= 110) & (win[:, :, 2] >= 170)   # grün -> gelb -> orange -> rot
    col = fill.mean(axis=0) >= .5
    idx = np.flatnonzero(col)
    if idx.size == 0:
        return None
    start = idx[0]
    if start > 14 * u:                                           # Anfang nicht am linken Balkenende: kein Balken
        return None
    end = start
    while end + 1 < col.size and (col[end + 1] or (end + 3 < col.size and col[end + 2:end + 4].any())):
        end += 1
    length = end - start + 1
    if length < 4 * u:
        return None
    return float(min(1.0, (length + 3 * u) / (HP_FULL_W * u)))


def safety(dist_mates, dist_enemies, hp=None):
    """Sicherheitsfaktor 0..100. 100: beide Mitspieler direkt dran, kein Gegner. 0: drei Gegner direkt dran, kein Mitspieler.

    Gegner und Mitspieler zählen mit 1 / (1 + (d / d0)^2): direkt am Spieler 1, bei d0 Kacheln 0,5, weit weg ≈ 0.
    threat/support sind auf 0..1 normiert; Mitspieler halbieren die Gefahr höchstens und heben die Grundsicherheit.
    """
    thr = min(1.0, sum(1 / (1 + (d / THREAT_D0) ** 2) for d in dist_enemies[:MAX_ENEMIES]) / MAX_ENEMIES)
    sup = min(1.0, sum(1 / (1 + (d / SUPPORT_D0) ** 2) for d in dist_mates[:MAX_MATES]) / MAX_MATES)
    danger = thr * (1 - 0.5 * sup)
    base = 0.7 + 0.3 * sup
    if hp is not None:                                           # wenig Leben: Gegner gefährlicher, Grundsicherheit niedriger
        danger = min(1.0, danger * (1 + (1 - hp)))
        base *= 0.45 + 0.55 * hp
    return 100.0 * (1 - danger) * base
