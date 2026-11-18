"""Eigenbewegung aus dem Bild: wie weit hat sich der Hintergrund des Spielfelds von Bild zu Bild verschoben (Phasenkorrelation, ohne KI)?

Die Kamera folgt dem Spieler. Läuft der Spieler, wandert der Hintergrund auf dem Bild in Gegenrichtung; an den Kartenrändern bleibt die Kamera
stehen und der Spieler wandert stattdessen auf dem Bild. Weltbewegung des Spielers = Bewegung der Figur auf dem Bild MINUS Verschiebung des Hintergrunds.
Ausgewertet wird nur das Spielfeld (ohne Joysticks, Knöpfe, Spielstand), damit feststehende Bedienelemente das Ergebnis nicht auf 0 ziehen."""
import math

import cv2
import numpy as np

import scene

SMALL = (362, 166)                      # Arbeitsgröße (1448x664 / 4)
FIELD = (.12, .14, .88, .72)            # x0, y0, x1, y1 des ausgewerteten Bereichs (Bruchteile)
MAX_STEP = (.08, .12)                   # größte plausible Verschiebung zwischen zwei Bildern (Bruchteile von Breite/Höhe); mehr = Ausreißer/Szenenwechsel
MIN_RESPONSE = .12                      # darunter ist die Messung unsicher (zu wenig Struktur / zu viel Bewegung im Bild)


def _prep(img):
    g = cv2.cvtColor(cv2.resize(img, SMALL, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    w, h = SMALL
    x0, y0, x1, y1 = int(FIELD[0] * w), int(FIELD[1] * h), int(FIELD[2] * w), int(FIELD[3] * h)
    return np.ascontiguousarray(g[y0:y1, x0:x1])


class MotionEstimator:
    """update(Bild) -> (dx, dy, response): Verschiebung des Hintergrunds seit dem vorigen Bild in Bildpunkten des Vollbilds
    (dx > 0: Hintergrund wanderte nach rechts). `total` ist die Summe (nur sichere Messungen)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.prev = None
        self.window = None
        self.total = [0.0, 0.0]
        self.n_ok = self.n_total = 0                                    # sichere / alle Messungen (für Aufrufer, die Unsicherheit beurteilen)
        self.last = (0.0, 0.0, 0.0)

    def update(self, img):
        if img is None or getattr(img, 'shape', None) is None:
            return self.last
        cur = _prep(img)
        if self.prev is None or self.prev.shape != cur.shape:
            self.prev, self.window = cur, cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
            self.last = (0.0, 0.0, 0.0)
            return self.last
        (sx, sy), resp = cv2.phaseCorrelate(self.prev, cur, self.window)
        self.prev = cur
        return self._accept(sx, sy, resp, img.shape)

    def _accept(self, sx, sy, resp, shape):
        h, w = shape[:2]
        self.n_total += 1
        fx, fy = w / SMALL[0], h / SMALL[1]                                   # Arbeitsgröße -> Vollbild
        dx, dy = sx * fx, sy * fy
        if resp < MIN_RESPONSE or abs(dx) > MAX_STEP[0] * w or abs(dy) > MAX_STEP[1] * h:    # unsicher oder Szenenwechsel
            self.last = (0.0, 0.0, resp)
            return self.last
        self.total[0] += dx
        self.total[1] += dy
        self.n_ok += 1
        self.last = (dx, dy, resp)
        return self.last


def to_tiles(dx, dy, w=1448.0):
    """Bildpunkte -> Kacheln (waagerecht 1 Kachel = TILE_W Bildbreiten, senkrecht um TILE_VY gestaucht)."""
    return dx / (scene.TILE_W * w), dy / (scene.TILE_W * w * scene.TILE_VY)


def world_position(total, me, w=1448.0, h=664.0):
    """Weltposition des Spielers (Bildpunkte, willkürlicher Ursprung) aus Hintergrundverschiebung und Position der Figur auf dem Bild."""
    return me['x'] * w - total[0], me['y'] * h - total[1]
