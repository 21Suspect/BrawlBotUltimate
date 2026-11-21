"""Brawl Ball: Mauern (gelbe Blöcke), Tonnen (blau/lila), Ball, Abstände und Sicherheitsfaktor – ohne KI.

Eingabe: aufrechtes BGR-Bild (Querformat). Ausgabe in Bruchteilen des Bildes (x nach rechts, y nach unten).
Abstände werden in Kacheln angegeben (1 Kachel = Breite eines Mauerblocks = TILE_W Bildbreiten).
"""
import json
import math
from pathlib import Path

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


def find_star_blocks(img, hsv=None):
    """Flipper-Karte ('Pinball'): Hindernisse sind magentarote Blöcke mit gelbem Stern (Oberseite) und bernsteinfarbener Vorderseite.
    Rückgabe wie find_walls: Liste von Umrissen (Bruchteile), Oberseite + Vorderseite. Nur Gebilde mit Stern zählen (die rosa/roten
    Bahnen am Rand und rote Lebensbalken haben keinen)."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    crimson = cv2.inRange(hsv, (160, 110, 100), (179, 255, 235))
    star = cv2.inRange(hsv, (17, 200, 225), (26, 255, 255))
    k = max(3, int(5 * u)) | 1
    top = cv2.morphologyEx(crimson | star, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    top = cv2.morphologyEx(top, cv2.MORPH_OPEN, np.ones((max(3, k - 2), max(3, k - 2)), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(top, connectivity=8)
    keep = np.zeros_like(top)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        edge = y <= 1 or x <= 1 or x + bw >= w - 1
        if bw < 30 * u or (bh < 24 * u and not edge) or bh < 10 * u or bw > 900 * u or bh > 600 * u:
            continue
        box = (labels[y:y + bh, x:x + bw] == i)
        if area / float(bw * bh) < .4:
            continue
        stars = int((star[y:y + bh, x:x + bw] > 0)[box].sum()) / float(area)
        reds = int((crimson[y:y + bh, x:x + bw] > 0)[box].sum()) / float(area)
        if area < 800 * u * u or reds < .35 or not (.08 <= stars <= .5):  # Sternblock: ~65 % magentarot + ~24 % gelber Stern (gemessen); nur Rot (Bahnen,
            continue                                                       # Figuren) oder nur Gelb (Kisten der anderen Karte) zählt nicht
        keep[labels == i] = 255
    fh = int(0.55 * TILE_W * w * TILE_VY)                            # Höhe der Vorderseite unter der Oberseite
    shifted = np.zeros_like(keep)
    shifted[fh:] = keep[:h - fh]
    body = cv2.bitwise_or(keep, shifted)
    cnts, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 600 * u * u:
            continue
        c = cv2.approxPolyDP(c, 3 * u, True)[:, 0, :]
        cx, cy = float(c[:, 0].mean()) / w, float(c[:, 1].mean()) / h
        if cx < .05 or cx > .95:
            continue
        if cy > .66 and (cx > .80 or cx < .18):                       # Bedienelemente (Joystick, Knöpfe)
            continue
        polys.append([(float(px) / w, float(py) / h) for px, py in c])
    return polys


def play_button(img, hsv=None):
    """Anteil leuchtend gelber Fläche unten rechts, wo im Hauptmenü der große SPIELEN-Knopf sitzt (Hauptmenü 0,76-0,78, im Kampf ~0).
    Live gesehen: grüne 'GRATIS'/'ONLINE'-Schilder im Hauptmenü wurden als eigene Figur erkannt -> Kampf im Menü."""
    h, w = img.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    r = hsv[int(.83 * h):int(.96 * h), int(.75 * w):int(.94 * w)]
    return float(((r[:, :, 0] >= 18) & (r[:, :, 0] <= 34) & (r[:, :, 1] > 150) & (r[:, :, 2] > 200)).mean())


def weiter_button(img, hsv=None):
    """Anteil kräftig blauer Fläche unten rechts, wo im Ergebnisbild der WEITER-Knopf sitzt (Ergebnisbild ~0,8, im Kampf meist < 0,2).
    Live gesehen: grüne Figuren/Namen im Ergebnisbild wurden als eigene Figur erkannt -> 18 s 'Kampf' auf dem Ergebnisbild."""
    h, w = img.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    r = hsv[int(.87 * h):int(.955 * h), int(.79 * w):int(.93 * w)]
    return float(((r[:, :, 0] >= 100) & (r[:, :, 0] <= 118) & (r[:, :, 1] > 150) & (r[:, :, 2] > 170)).mean())


def menu_screen(img, hsv=None):
    """Sicher ein Menü (Hauptmenü mit SPIELEN oder Ergebnisbild mit WEITER)? -> 'lobby' / 'result' / None."""
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if play_button(img, hsv) > .5:
        return 'lobby'
    if weiter_button(img, hsv) > .6:
        return 'result'
    return None


GOAL_FRAME_HSV = ((104, 140, 150), (119, 215, 225))     # blauer Torrahmen (Volltrefferpark, live gemessen: H 108-117, S 145-204, V 167-197)


def find_goal_frames(img, hsv=None):
    """Torrahmen als Mauer (live gesehen: Spieler steckte im eigenen Tor fest, weil Pfosten/Latte nicht als Hindernis galten).
    Ein Tor ist ein großes, dünnes U: breit, hoch, wenig gefüllt, mit Pfosten am linken und rechten Rand. Rückgabe wie find_walls."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, *GOAL_FRAME_HSV), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    polys = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if bw < 300 * u or bh < 150 * u or bw > 1100 * u or a < 3000 * u * u or a / float(bw * bh) > .3:
            continue
        comp = (labels[y:y + bh, x:x + bw] == i)
        side = max(2, int(.08 * bw))
        left, right = comp[:, :side].any(axis=1).mean(), comp[:, -side:].any(axis=1).mean()
        if left < .5 or right < .5:                                    # beide Pfosten über die halbe Höhe
            continue
        body = cv2.dilate(comp.astype(np.uint8) * 255, np.ones((max(3, int(6 * u)) | 1,) * 2, np.uint8))
        cnts, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            if cv2.contourArea(c) < 200 * u * u:
                continue
            c = cv2.approxPolyDP(c, 2 * u, True)[:, 0, :]
            polys.append([(float(px + x) / w, float(py + y) / h) for px, py in c])
    return polys


def find_terrain(img, hsv=None):
    """Mauern und Tonnen des Bildes. Auf der Flipper-Karte (mindestens 2 Sternblöcke) gibt es keine Tonnen: die blau/lila Flächen dort sind
    Bodenmarkierungen und würden sonst als Tonnen erkannt."""
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    stars = find_star_blocks(img, hsv)
    walls = find_walls(img, hsv)
    if len(stars) >= 2:
        return dict(walls=walls + stars, drums=[], map='flipper')
    return dict(walls=walls + stars + find_goal_frames(img, hsv), drums=find_drums(img, hsv), map='standard')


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
BUTTON_ZONES = ((.811, .889), (.738, .753), (.678, .886), (.887, .455))   # Gadget, Super, Hypercharge, Chat-Blase rechts: runde Knöpfe sehen wie ein Ball aus
BUTTON_R = .05                                                    # Radius (Bruchteil der Bildbreite)


def _on_button(cx, cy, w, h):
    return any(math.hypot(cx / w - bx, (cy / h - by) * h / w) < BUTTON_R for bx, by in BUTTON_ZONES)


def _pick(cands, w, h, prev):
    """Bester Kandidat (Bildpunkte cx, cy, r, score) – mit kleinem Bonus nahe der letzten Position prev=(x, y) (Bruchteile)."""
    best, best_score = None, 0.0
    for cx, cy, r, score in cands:
        if prev is not None:
            d = math.hypot((cx / w - prev[0]) * w, (cy / h - prev[1]) * h) / (w * .1)
            score += .35 * max(0.0, 1.0 - d)
        if score > best_score:
            best, best_score = (cx, cy, r), score
    if best is None:
        return None
    return dict(x=best[0] / w, y=best[1] / h, r=best[2] / w)


def find_ball_pink(img, hsv=None, prev=None):
    """Ball der Flipper-Karte: rosa Kugel mit dunklem Rand und weißen Bögen daneben (zum Teil von Büschen verdeckt).
    -> dict(x, y, r) oder None. Rosa Fläche H 140-172, rund (Seitenverhältnis .5-1.9), ~24-52 Pixel (bei 1448 Breite); die rosa Figuren sind größer,
    die rosa Bahnen am Rand lang gestreckt; zusätzlich müssen weiße Bogenstücke in der Nähe liegen."""
    h, w = img.shape[:2]
    return _pick(pink_candidates(img, hsv), w, h, prev)


def pink_candidates(img, hsv=None):
    """Alle Kandidaten für die rosa Kugel MIT weißen Bögen (frei liegender Ball): Liste (cx, cy, r, score) in Bildpunkten."""
    return [c[:4] for c in _pink(img, hsv) if c[4]]


def _pink(img, hsv=None):
    """Rosa Kugeln: Liste (cx, cy, r, score, hat_bögen). Ohne Bögen = vermutlich gehaltener Ball (oder etwas Rosafarbenes)."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (138, 45, 150), (166, 235, 255))                 # H <= 166: die magentaroten Blockoberseiten (H ~167) gehören nicht dazu
    white = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 235)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if not (33 * u <= bw <= 72 * u and 33 * u <= bh <= 72 * u) or not (.5 <= bw / bh <= 1.9) or area < 280 * u * u:
            continue
        if area / float(bw * bh) < .38:                              # (zum Teil von Büschen verdeckt: weniger gefüllt)
            continue
        cx, cy, r = x + bw / 2, y + bh / 2, (bw + bh) / 4
        if _on_button(cx, cy, w, h) or (cy < .12 * h and (cx < .26 * w or cx > .70 * w)):
            continue
        x0, x1, y0, y1 = int(max(0, cx - 3 * r)), int(min(w, cx + 3 * r)), int(max(0, cy - 3 * r)), int(min(h, cy + 3 * r))
        arcs = int(white[y0:y1, x0:x1].sum())
        yy, xx = np.mgrid[y0:y1, x0:x1]
        dd = np.hypot(xx - cx, yy - cy)
        ring = int((hsv[y0:y1, x0:x1, 2][(dd > r * .9) & (dd < r * 1.5)] < 60).sum())
        if ring > 120 * (r / 18.0) ** 2:                              # Kugel hat nur einen dünnen dunklen Rand; Figuren/Schatten ringsum sind viel dunkler
            continue
        has_arcs = arcs >= 25 * u * u * 4
        out.append((cx, cy, r, min(1.0, area / (r * r * 3.0)) + min(1.0, arcs / 400.0), has_arcs))
    return out


def find_ball(img, hsv=None, prev=None, flipper=None):
    """Ball -> dict(x, y, r) oder None. flipper=True: erst die rosa Kugel der Flipper-Karte, dann der Standard-Ball; False: nur Standard-Ball
    (auf anderen Karten gibt es rosa Figuren/Gegenstände, die sonst fälschlich als Ball gelten); None: wie True."""
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    pink = find_ball_pink(img, hsv, prev) if flipper is not False else None
    return pink if pink else find_ball_classic(img, hsv, prev)


def find_ball_classic(img, hsv=None, prev=None):
    """Ball -> dict(x, y, r) oder None. Dicker schwarzer Rand + schwarze Fünfecke: dunkle Fläche von Ballgröße
    (rund, ~37-59 px bei 1448 Breite) mit hellem, wenig gesättigtem Inneren. Zwei Dunkelschwellen (V<90, V<110),
    großzügige Maße; prev=(x, y) in Bruchteilen bevorzugt Kandidaten nahe der letzten Ballposition."""
    h, w = img.shape[:2]
    return _pick(classic_candidates(img, hsv), w, h, prev)


def classic_candidates(img, hsv=None):
    """Alle Kandidaten für den Standard-Ball: Liste (cx, cy, r, score) in Bildpunkten (score ohne Bonus für die letzte Position)."""
    h, w = img.shape[:2]
    u = w / REF_W
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v, sat = hsv[:, :, 2], hsv[:, :, 1]
    light_px = (v >= 150) & (sat <= 110)
    out = []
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
            if (cx > .80 * w and cy > .62 * h) or _on_button(cx, cy, w, h):   # Knöpfe unten rechts, Super/Gadget
                continue
            gy, gx = np.mgrid[y:y + bh, x:x + bw]
            inner = (gx - cx) ** 2 + (gy - cy) ** 2 <= (.8 * r) ** 2
            light = float(light_px[y:y + bh, x:x + bw][inner].mean())
            if light < .28:
                continue
            out.append((cx, cy, r, light - abs(fill - .22)))
    return out


def ball_candidates(img, hsv=None, flipper=None):
    """Alle Ball-Kandidaten als Liste dict(x, y, r, score, kind, arcs) in Bruchteilen (für ball.BallTracker).

    Ein frei liegender Ball hat auf jeder Karte zwei weiße Bögen um sich (die Kugel selbst sieht je Karte anders aus); hält ein Spieler den
    Ball, fehlen die Bögen. Darum:
      - Bogen-Kandidaten (arc_candidates) finden den freien Ball unabhängig von seiner Farbe;
      - Kugel-Kandidaten (rosa Kugel / Standard-Ball) mit Bögen in der Nähe sind sicher (arcs >= 1, hohe Güte);
      - Kugeln ohne Bögen (arcs = 0) sind ein gehaltener Ball oder ein Fehlgriff – der BallTracker nimmt sie nur neben einer Figur an.
    flipper wie bei find_ball: True/None: rosa Kugel und Standard-Ball, False: nur Standard-Ball."""
    h, w = img.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    bodies = []
    if flipper is not False:
        bodies += [dict(x=cx / w, y=cy / h, r=r / w, score=s + .25, kind='pink', arcs=0) for cx, cy, r, s, _a in _pink(img, hsv)]   # Bögen nur aus arc_candidates (die weiße Zählung von _pink fällt auf 'Verl.' & Co. herein)
    if not bodies or flipper is not True:
        bodies += [dict(x=cx / w, y=cy / h, r=r / w, score=s, kind='classic', arcs=0) for cx, cy, r, s in classic_candidates(img, hsv)]
    arcs = arc_candidates(img, hsv)
    used = set()
    for b in bodies:                                         # Kugel + Bögen um dieselbe Mitte -> sicherer freier Ball
        for i, a in enumerate(arcs):
            if math.hypot((a['x'] - b['x']) * w, (a['y'] - b['y']) * h) < max(.7 * a['R'] * w, 2.2 * b['r'] * w):
                b['arcs'] = max(b['arcs'], a['n'])
                b['score'] += .8 + .2 * (a['n'] >= 2)
                used.add(i)
        if b['kind'] == 'pink' and not b['arcs']:
            b['score'] -= .6                                 # rosa Kugel ohne Bögen: gehalten oder Fehlgriff
    for i, a in enumerate(arcs):                             # Bögen ohne erkannte Kugel (Kugel anderer Farbe / verdeckt)
        if i not in used and a['body']:
            bodies.append(dict(x=a['x'], y=a['y'], r=.55 * a['R'], score=1.5 if a['n'] >= 2 else .9, kind='arcs', arcs=a['n']))
    for b in bodies:
        b['look'] = ball_look(hsv, b['x'] * w, b['y'] * h, b['r'] * w)
    return bodies


def ball_look(hsv, cx, cy, r):
    """Aussehen einer Kugel für den Vergleich mit dem gelernten Ball (ball.BallTracker): (Radius px, Farbton, Sättigung, Helligkeit,
    Helligkeits-Streuung). Echter Ball (Flipper): r 15-21, V ~200, Streuung 12-32 (Glanz/Schatten); Effekte kleiner oder flach und dunkler."""
    h, w = hsv.shape[:2]
    R = max(3, int(r * .7))
    x0, x1, y0, y1 = int(cx - R), int(cx + R), int(cy - R), int(cy + R)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    p = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    ang = p[:, 0] * (math.pi / 90)
    hue = (math.degrees(math.atan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    return (float(r), float(hue), float(p[:, 1].mean()), float(p[:, 2].mean()), float(p[:, 2].std()))


ARC_R = (16, 50)                  # Bogenradius (Bildpunkte bei 1448 Breite) – etwa doppelter Kugelradius
ARC_COVER = (60, 175)             # überdeckter Winkel eines Bogens (Grad): Ballbögen 105-165°; der Ring der rosa 'Planeten'-Geschosse ~195°, Ziffern '0' geschlossen
ARC_THICK = (2.5, 12)             # Strichstärke


def _fit_circle(xs, ys):
    A = np.c_[2 * xs, 2 * ys, np.ones_like(xs)]
    c, *_ = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)
    cx, cy = c[0], c[1]
    r = math.sqrt(max(c[2] + cx * cx + cy * cy, 0.0))
    return cx, cy, r, float(np.abs(np.hypot(xs - cx, ys - cy) - r).mean())


def arc_candidates(img, hsv=None):
    """Weiße Bögen um den frei liegenden Ball (farbunabhängig) -> Liste dict(x, y, R, n, body) in Bruchteilen (R in Bildbreiten).
    Je weißem Bauteil wird ein Kreis eingepasst (offener Bogen, passender Radius, Strichstärke, Winkel); Bögen mit gemeinsamer Mitte werden
    zusammengefasst (n = Anzahl, meist 2 – einer kann von Büschen/Figuren verdeckt sein). body = innen liegt eine runde Kugel mit Rand."""
    h, w = img.shape[:2]
    k = w / 1448.0
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 215)).astype(np.uint8)
    n, labels, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    found = []
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if a < 40 * k * k or a > 900 * k * k or max(bw, bh) < 14 * k or max(bw, bh) > 70 * k or a / float(bw * bh) > .6:
            continue
        cx_px, cy_px = x + bw / 2, y + bh / 2
        if _on_button(cx_px, cy_px, w, h) or (cy_px < .12 * h and (cx_px < .26 * w or cx_px > .70 * w)):
            continue
        comp = (labels[y:y + bh, x:x + bw] == i).astype(np.uint8)
        filled = comp.copy()
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        if filled.sum() > 1.5 * a:                               # geschlossener Ring (Ziffer '0', Kreis): kein Bogen
            continue
        ys, xs = np.nonzero(comp)
        cx, cy, r, res = _fit_circle(xs.astype(float) + x, ys.astype(float) + y)
        if not (ARC_R[0] * k <= r <= ARC_R[1] * k) or res > .22 * r:
            continue
        ang = np.arctan2(ys + y - cy, xs + x - cx)
        cov = float((np.histogram(ang, bins=24, range=(-math.pi, math.pi))[0] > 0).mean() * 360)
        if not (ARC_COVER[0] <= cov <= ARC_COVER[1]):
            continue
        thick = a / (r * math.radians(cov))
        if not (ARC_THICK[0] * k <= thick <= ARC_THICK[1] * k):
            continue
        found.append([cx, cy, r, 1])
    groups = []
    for cx, cy, r, _n in found:                                  # Bögen mit gemeinsamer Mitte zusammenfassen
        for g in groups:
            if math.hypot(cx - g[0], cy - g[1]) < .45 * max(r, g[2]) and abs(r - g[2]) < .4 * max(r, g[2]):
                g[0], g[1], g[2], g[3] = (g[0] * g[3] + cx) / (g[3] + 1), (g[1] * g[3] + cy) / (g[3] + 1), (g[2] * g[3] + r) / (g[3] + 1), g[3] + 1
                break
        else:
            groups.append([cx, cy, r, 1])
    return [dict(x=cx / w, y=cy / h, R=r / w, n=int(c), body=_ball_body(hsv, cx, cy, r)) for cx, cy, r, c in groups]


def _ball_body(hsv, cx, cy, R):
    """Liegt innerhalb des Bogens eine farbige Kugel? Die Kugel ist einfarbig und gesättigt (Farbton-Streuung <= 25, Sättigung >= 90);
    Ziffern '0' der Anzeigetafel und Schildblasen sind grau/blass, Figuren bunt gemischt (gemessen an logs/burst). Der schwarz-weiße
    Standard-Ball wird nicht hierüber, sondern über classic_candidates + Bögen erkannt."""
    h, w = hsv.shape[:2]
    rr = int(.4 * R)
    x0, x1, y0, y1 = int(cx - rr), int(cx + rr), int(cy - rr), int(cy + rr)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h or rr < 3:
        return False
    core = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
    hue = core[:, 0] * (2 * math.pi / 180)
    spread = math.degrees(math.sqrt(max(0.0, -2 * math.log(max(1e-6, math.hypot(np.cos(hue).mean(), np.sin(hue).mean())))))) / 2   # zirkuläre Streuung in OpenCV-Einheiten
    return bool(spread <= 25 and core[:, 1].mean() >= 90 and core[:, 2].mean() >= 90)


# ---- Büsche --------------------------------------------------------------------------------
PALETTES = Path(__file__).with_name('palettes.json')


def load_palettes(kind):
    """Farbbereiche einer Objektart aus palettes.json -> Liste ((lo), (hi)). Büsche sind überall dasselbe Modell, nur die Farbe hängt von
    der Karte ab (türkis, wüstenbeige, grün …); neue Stile werden mit tools/calibrate_colors.py eingetragen."""
    try:
        d = json.loads(PALETTES.read_text())[kind]
        return [(tuple(lo), tuple(hi)) for lo, hi in d.values()]
    except (OSError, ValueError, KeyError):
        return [((90, 195, 120), (99, 255, 200))]


BUSH_HSV = load_palettes('bush')                    # Liste von Farbbereichen; türkis (Flipper) gemessen: H 94-97, S 220-250, V 150-185


def find_bushes(img, hsv=None, scale=4):
    """Büsche -> Maske (verkleinert um `scale`, uint8 0/255) – darin verschwinden Figuren; Gegner, die dort verloren gehen, merkt sich der Tracker länger."""
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    small = hsv[::scale, ::scale]
    m = np.zeros(small.shape[:2], np.uint8)
    for lo, hi in BUSH_HSV:
        m |= cv2.inRange(small, lo, hi)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    min_area = (40.0 / scale) ** 2 * (img.shape[1] / 1448.0) ** 2
    for i in range(1, n):
        if stats[i][4] >= min_area:
            keep[labels == i] = 255
    return keep


def in_mask(mask, x, y, pad=0):
    """Liegt der Punkt (Bruchteile) in der Maske (oder höchstens `pad` Maskenpunkte daneben)?"""
    if mask is None:
        return False
    mh, mw = mask.shape[:2]
    cx, cy = int(x * mw), int(y * mh)
    x0, x1, y0, y1 = max(0, cx - pad), min(mw, cx + pad + 1), max(0, cy - pad), min(mh, cy + pad + 1)
    if x0 >= x1 or y0 >= y1:
        return False
    return bool(mask[y0:y1, x0:x1].any())


# ---- Abstände und Sicherheit ----------------------------------------------------------------
def tiles(a, b, w, h):
    """Abstand zweier Punkte (Bruchteile) in Kacheln – über das Kameramodell (camera.py, Perspektive)."""
    import camera
    return camera.tiles(a, b)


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


def raster_polys(polys, w=362, h=166):
    """Umrisse (Bruchteile) -> Maske (h, w) uint8 0/255."""
    m = np.zeros((h, w), np.uint8)
    for poly in polys:
        if len(poly) >= 3:
            cv2.fillPoly(m, [np.array([[p[0] * w, p[1] * h] for p in poly], np.int32)], 255)
    return m


def mask_polys(mask, min_area=12):
    """Maske -> Umrisse (Bruchteile)."""
    h, w = mask.shape[:2]
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        c = cv2.approxPolyDP(c, 1.2, True)[:, 0, :]
        if len(c) >= 3:
            out.append([(float(x) / w, float(y) / h) for x, y in c])
    return out


def occlusion_boxes(tr):
    """Bildbereiche, die Name/Lebensbalken/Zahlen verdecken (Bruchteile x0, y0, x1, y1): über dem eigenen Spieler (Name, Leben, Munition) und
    über jedem Mitspieler/Gegner (Zahl + Balken). Dahinter liegende Mauern sieht der Erkenner dort nicht."""
    boxes = []
    me = (tr or {}).get('me')
    if me:
        boxes.append((me['bar_x'] - .06, me['bar_y'] - .075, me['bar_x'] + .06, me['bar_y'] + .06))
    for kind in ('mates', 'enemies'):
        for f in (tr or {}).get(kind) or []:
            boxes.append((f['bar_x'] - .04, f['bar_y'] - .07, f['bar_x'] + .04, f['bar_y'] + .025))
    return boxes




class TerrainMemory:
    """Gelände über mehrere Bilder: die Kartenart wird per Abstimmung bestimmt und bleibt für den ganzen Kampf (kein Hin- und Herspringen zwischen
    'flipper' und 'standard' auf dunklen Respawn-Bildern). Auf Bildern, die nicht zur festgestellten Karte passen (z. B. violett abgedunkelt nach dem
    Tod), wird das letzte gute Gelände weiterverwendet."""

    VOTES = 9
    NEED = 3

    def __init__(self):
        self.reset()

    def reset(self):
        self.votes = []
        self.kind = None
        self.last = None
        self.prev_mask = None

    def update(self, img, hsv=None, shift=None, occ=None):
        """shift = (dx, dy) Hintergrundverschiebung seit dem vorigen Bild in Bildpunkten (motion.py), occ = verdeckte Bereiche (occlusion_boxes):
        dort wird die Mauermaske des vorigen Bildes (um shift verschoben) übernommen – Name/Lebensbalken des Spielers verdecken sonst Mauern darüber."""
        t = self._update_kind(img, hsv)
        return self._fill_occluded(t, img, shift, occ)

    def _fill_occluded(self, t, img, shift, occ):
        H, W = img.shape[:2]
        mw, mh = 362, 166
        cur = raster_polys(t['walls'], mw, mh)
        prev = self.prev_mask
        out_walls = t['walls']
        if prev is not None and occ and not self.dark_frame(img):
            dx, dy = (shift or (0.0, 0.0))
            M = np.float32([[1, 0, dx * mw / W], [0, 1, dy * mh / H]])
            moved = cv2.warpAffine(prev, M, (mw, mh), flags=cv2.INTER_NEAREST)
            om = np.zeros((mh, mw), np.uint8)
            for x0, y0, x1, y1 in occ:
                cv2.rectangle(om, (int(max(0, x0) * mw), int(max(0, y0) * mh)), (int(min(1, x1) * mw), int(min(1, y1) * mh)), 255, -1)
            fill = cv2.bitwise_and(cv2.bitwise_and(moved, om), cv2.bitwise_not(cur))
            fill = cv2.morphologyEx(fill, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            if fill.any():
                out_walls = t['walls'] + mask_polys(fill)
                cur = cv2.bitwise_or(cur, fill)
        self.prev_mask = cur
        return dict(t, walls=out_walls)

    @staticmethod
    def dark_frame(img):
        return float(img.mean()) < 40

    def _update_kind(self, img, hsv=None):
        t = find_terrain(img, hsv)
        self.votes = (self.votes + [t['map']])[-self.VOTES:]
        if self.kind is None and self.votes.count('flipper') >= self.NEED:
            self.kind = 'flipper'
        if self.kind == 'flipper':
            if t['map'] == 'flipper':
                if self.last is None or len(t['walls']) >= .5 * len(self.last['walls']):
                    self.last = t
                    return t
            return self.last if self.last is not None else dict(walls=[], drums=[], map='flipper')    # abgedunkelt/verdeckt: letztes gutes Gelände
        return t
