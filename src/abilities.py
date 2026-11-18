"""Sind Super, Gadget und Hypercharge bereit? Aus der Farbe der runden Knöpfe unten rechts (ohne KI).

Gemessen am iPhone (1448x664):
  Super    bereit = orange/gelber Totenkopf (60-70 % Orange im Knopf); nicht bereit = weiß/grau (kaum Sättigung) oder dunkelblau (< 20 % Orange)
  Gadget   bereit = grüner Knopf (~67 % Grün); verbraucht/leer = dunkel
  Hyper    nicht zuverlässig erkennbar (der Knopf ist so violett wie der Boden der Flipper-Karte): ready_map liefert None, der Bot nutzt dafür Zeitabstände"""
import cv2
import numpy as np

BUTTONS = {'gadget': (.811, .889), 'super': (.738, .753), 'hyper': (.678, .886)}   # wie controls.BUTTONS
RADIUS = .028                                                                        # Anteil der Bildbreite
RANGES = {'super': ((8, 140, 170), (36, 255, 255)), 'gadget': ((40, 100, 90), (85, 255, 255)), 'hyper': ((120, 60, 90), (165, 255, 255))}
MIN_FRAC = {'super': .40, 'gadget': .40, 'hyper': .40}


def fraction(img, name, hsv=None):
    """Anteil der Knopf-Fläche in der Farbe 'bereit' (0..1)."""
    h, w = img.shape[:2]
    if hsv is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    cx, cy = BUTTONS[name]
    r = int(RADIUS * w)
    if r < 3:                                                    # Bild viel zu klein
        return 0.0
    x0, x1, y0, y1 = int(cx * w) - r, int(cx * w) + r, int(cy * h) - r, int(cy * h) + r
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return 0.0
    patch = hsv[y0:y1, x0:x1]
    yy, xx = np.mgrid[-r:r, -r:r]
    disc = (xx * xx + yy * yy) <= r * r
    lo, hi = RANGES[name]
    m = cv2.inRange(patch, lo, hi) > 0
    return float(m[disc].mean())


def ready(img, name, hsv=None):
    return fraction(img, name, hsv) >= MIN_FRAC[name]


def ready_map(img):
    """{'super': bool, 'gadget': bool, 'hyper': None (unbekannt)}"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return {'super': ready(img, 'super', hsv), 'gadget': ready(img, 'gadget', hsv), 'hyper': None}
