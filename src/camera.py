"""Exact screen <-> ground conversion for the Brawl Stars camera (fixed tilt with perspective).

Until Nov 19 2026 the bot converted screen offsets to tiles with constants (scene.TILE_W = 47.8 px per tile horizontally,
TILE_VY = 0.8 vertically). Aligning the detected walls with the real map grids (data/game/brawl_ball.json, 1 tile = 300 game units)
showed the camera has perspective: one tile is 43.4 x 33.5 px near the top of the screen, 46.4 x 38.3 px in the middle and
49.4 x 43.5 px near the bottom. Distances to enemies above us were underestimated by up to ~14 % (the bot fired too early).

src/camera.json holds the homography H: ground (tiles, relative to the ground point under the screen centre; x right, y down) -> screen
pixels of the 1448x664 frame. The camera orientation never changes in a match, so H is valid for every frame; only the camera position
moves (map localization, maploc.py, finds that). Positions in the bot are fractions of the frame (x, y in 0..1)."""
import json
import math
from pathlib import Path

import numpy as np

_DATA = json.loads(Path(__file__).with_name('camera.json').read_text())
FW, FH = _DATA['frame']
H = np.array(_DATA['H'], dtype=np.float64)
HI = np.linalg.inv(H)


def ground(x, y):
    """Screen fractions -> ground tiles relative to the point under the screen centre."""
    px, py = x * FW, y * FH
    d = HI[2, 0] * px + HI[2, 1] * py + HI[2, 2]
    return (HI[0, 0] * px + HI[0, 1] * py + HI[0, 2]) / d, (HI[1, 0] * px + HI[1, 1] * py + HI[1, 2]) / d


def screen(gx, gy):
    """Ground tiles (relative to the screen-centre ground point) -> screen fractions."""
    d = H[2, 0] * gx + H[2, 1] * gy + H[2, 2]
    return (H[0, 0] * gx + H[0, 1] * gy + H[0, 2]) / d / FW, (H[1, 0] * gx + H[1, 1] * gy + H[1, 2]) / d / FH


def tile_vec(a, b):
    """Ground vector in tiles from figure a to figure b (dicts with x, y in screen fractions)."""
    ax, ay = ground(a['x'], a['y'])
    bx, by = ground(b['x'], b['y'])
    return bx - ax, by - ay


def offset(a, dx, dy):
    """Screen position (fractions) of the ground point dx, dy tiles away from figure a."""
    ax, ay = ground(a['x'], a['y'])
    return screen(ax + dx, ay + dy)


def tiles(a, b):
    v = tile_vec(a, b)
    return math.hypot(v[0], v[1])
