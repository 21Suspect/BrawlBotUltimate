"""Spielstand (Tore) aus den Ziffern oben links (eigenes Team, blau) und oben rechts (Gegner, rot) lesen.

Texterkennung liest 1, 2, 3 … sicher, die 0 oft nicht: eine weiße Fläche mit Loch ohne Texterkennungs-Ergebnis zählt darum als 0."""
import re

import cv2
import numpy as np

# Ausschnitte (Bruchteile des Bildes): x0, x1, y0, y1 – die Ziffer sitzt mittig im Schild und wandert beim Führen leicht (Ball wird größer)
LEFT = (.065, .125, .015, .09)
RIGHT = (.895, .945, .015, .09)


def _crop(img, box):
    h, w = img.shape[:2]
    x0, x1, y0, y1 = box
    return img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def _white(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] > 215) & (hsv[:, :, 1] < 70)).astype(np.uint8) * 255


def _has_hole_blob(crop):
    """Weiße Ziffer mit Loch (0, 6, 8, 9) -> True; ein Klecks ohne Loch (1, 2, 3 …) -> False; nichts Ziffernähnliches -> None."""
    m = _white(crop)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return None
    ch, cw = crop.shape[:2]
    best = None
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if h < .3 * ch or h > .95 * ch or w > .9 * cw or cv2.contourArea(c) < .02 * ch * cw:
            continue
        if best is None or w * h > best[1]:
            best = (i, w * h)
    if best is None:
        return None
    return hier[0][best[0]][2] != -1


def read_digit(img, box, ocr_fn=None):
    """Eine Ziffer (int) oder None. ocr_fn(Bild) -> [(text, x, y, w, h)] (Standard: navigator.ocr)."""
    crop = _crop(img, box)
    if crop.size == 0:
        return None
    hole = _has_hole_blob(crop)
    if hole is None:
        return None
    if ocr_fn is None:
        from navigator import ocr as ocr_fn
    big = cv2.resize(crop, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    nums = [t[0].strip() for t in ocr_fn(big) if re.fullmatch(r'\d{1,2}', t[0].strip())]
    if nums:
        return int(nums[0])
    return 0 if hole else None


def read_score(img, ocr_fn=None):
    """(eigene Tore, gegnerische Tore); jeweils None, wenn nicht lesbar."""
    return read_digit(img, LEFT, ocr_fn), read_digit(img, RIGHT, ocr_fn)
