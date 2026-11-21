"""Procedural props for synthetic frames: soccer ball (mesh + texture), the two white arcs around a free
ball, small turret/pet stand-ins for summons, bush occluders, projectiles and simple effects.
All generated from scratch (no game assets)."""
import math
from functools import lru_cache

import cv2
import numpy as np

from .standin import _sphere, _cylinder, _box, _xform


@lru_cache(maxsize=1)
def ball_texture(size=256):
    """Equirectangular soccer-ball texture: black patches around the 12 icosahedron vertices, seams."""
    phi = (1 + 5 ** .5) / 2
    V = np.array([[-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0], [0, -1, phi], [0, 1, phi],
                  [0, -1, -phi], [0, 1, -phi], [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1]], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    h, w = size // 2, size
    v, u = np.mgrid[0:h, 0:w]
    th = (v + .5) / h * np.pi
    ph = (u + .5) / w * 2 * np.pi
    D = np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1)
    dots = D @ V.T
    best = dots.max(-1)
    second = np.sort(dots, -1)[..., -2]
    img = np.full((h, w, 4), 255, np.uint8)
    img[..., :3] = (238, 240, 250)
    black = best > np.cos(0.33)
    img[black, :3] = (28, 28, 38)
    seam = (np.abs(best - second) < .025) & ~black
    img[seam, :3] = (150, 155, 175)
    return img


@lru_cache(maxsize=4)
def ball_mesh(radius=.43):
    pos, nrm, idx = _sphere(radius, radius, radius, 24, 16)
    th = np.arccos(np.clip(nrm[:, 1], -1, 1))
    ph = np.arctan2(nrm[:, 2], nrm[:, 0]) % (2 * np.pi)
    uv = np.stack([ph / (2 * np.pi), th / np.pi], 1).astype(np.float32)
    return pos.astype(np.float32), nrm.astype(np.float32), uv, idx.astype(np.int64)


def ball_item(xy, z=None, radius=.43, spin=0.0):
    """Render item (world coords; model Y-up -> world Z-up) for the ball resting at ground point xy."""
    pos, nrm, uv, idx = ball_mesh(radius)
    c, s = math.cos(spin), math.sin(spin)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    p = pos @ R.T
    n = nrm @ R.T
    P = np.stack([p[:, 0], p[:, 2], p[:, 1]], 1) + [xy[0], xy[1], radius if z is None else z]
    N = np.stack([n[:, 0], n[:, 2], n[:, 1]], 1)
    return dict(pos=P.astype('f4'), nrm=N.astype('f4'), uv=uv, idx=idx, tex=ball_texture(), color=(1, 1, 1, 1),
                ambient=.72, key=.4, rim=.12)


def ball_arcs(img, cam, xy, anchor=(0, 0), r=.75, rot=0.0, width=80.0, thickness=5, alpha=.95):
    """The two white arcs the game draws around a free ball (ground ellipse segments)."""
    for k in range(2):
        a0 = rot + k * np.pi - np.radians(width) / 2
        t = np.linspace(a0, a0 + np.radians(width), 24)
        P = np.c_[xy[0] + r * np.cos(t), xy[1] + r * np.sin(t), np.zeros(len(t))]
        uv, _ = cam.project(P, anchor)
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.polylines(m, [np.round(uv * 4).astype(np.int32)], False, 255, thickness, cv2.LINE_AA, shift=2)
        _blend(img, m, (250, 250, 250), alpha)


def turret_items(xy, rng, team_col=(1, 1, 1)):
    """Small summon stand-in (turret / pet box) as render items."""
    col = tuple(float(c) for c in rng.uniform(.3, .9, 3)) + (1.0,)
    parts = [_xform(_cylinder(.38, .32, .35, 14), t=(0, 0, 0)), _xform(_sphere(.3, .25, .3, 12, 8), t=(0, .45, 0)),
             _xform(_box(.12, .12, .45), t=(0, .5, .25))]
    items = []
    for k, (p, n, i) in enumerate(parts):
        P = np.stack([p[:, 0], p[:, 2], p[:, 1]], 1) + [xy[0], xy[1], 0]
        N = np.stack([n[:, 0], n[:, 2], n[:, 1]], 1)
        items.append(dict(pos=P.astype('f4'), nrm=N.astype('f4'), uv=None, idx=i, tex=None,
                          color=col if k != 2 else (.25, .25, .3, 1)))
    return items


# ---------------------------------------------------------------------------------------------- 2D effects
BUSH_GREENS = [(42, 150, 48), (50, 168, 54), (64, 176, 62), (34, 124, 42), (76, 182, 70)]  # real bushes: g < 190


def bush_patch(img, x0, y0, x1, y1, rng, alpha=1.0):
    """Stylised grass block (many leaf blades) covering the box; rounded top edge."""
    w, h = int(x1 - x0), int(y1 - y0)
    if w < 4 or h < 4:
        return
    layer = np.zeros((h + 20, w + 8, 4), np.uint8)
    base = np.zeros(layer.shape[:2], np.uint8)
    cv2.rectangle(base, (4, 14), (w + 3, h + 19), 255, -1)
    layer[base > 0, :3] = BUSH_GREENS[0]
    layer[base > 0, 3] = 255
    n = int(w * h / 18) + 10
    for _ in range(n):
        bx = rng.uniform(2, w + 6)
        by = rng.uniform(10, h + 18)
        L = rng.uniform(6, 13)
        ang = rng.uniform(-.5, .5)
        tip = (bx + math.sin(ang) * L, by - math.cos(ang) * L)
        pts = np.array([[bx - 3, by], [bx + 3, by], tip], np.int32)
        c = BUSH_GREENS[int(rng.integers(len(BUSH_GREENS)))]
        cv2.fillConvexPoly(layer, pts, (*c, 255), cv2.LINE_AA)
        cv2.polylines(layer, [pts], True, (30, 90, 40, 255), 1, cv2.LINE_AA)
    X0, Y0 = int(x0) - 4, int(y0) - 14
    _paste_rgba(img, layer, X0, Y0, alpha)


def _paste_rgba(img, layer, X0, Y0, alpha=1.0):
    h, w = layer.shape[:2]
    a0x, a0y = max(0, -X0), max(0, -Y0)
    b0x, b0y = max(0, X0), max(0, Y0)
    ww = min(w - a0x, img.shape[1] - b0x)
    hh = min(h - a0y, img.shape[0] - b0y)
    if ww <= 0 or hh <= 0:
        return
    L = layer[a0y:a0y + hh, a0x:a0x + ww].astype(np.float32)
    a = L[..., 3:4] / 255.0 * alpha
    R = img[b0y:b0y + hh, b0x:b0x + ww].astype(np.float32)
    img[b0y:b0y + hh, b0x:b0x + ww] = np.clip(R * (1 - a) + L[..., :3] * a, 0, 255).astype(np.uint8)


PROJ_COLS = [(255, 230, 90), (255, 160, 50), (120, 220, 255), (255, 90, 200), (160, 255, 120), (255, 255, 255)]


def projectile(img, x, y, ang, length, width, col, glow=True):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(m, (int(x), int(y)), (max(1, int(length / 2)), max(1, int(width / 2))), math.degrees(ang), 0, 360, 255, -1, cv2.LINE_AA)
    if glow:
        _blend(img, cv2.GaussianBlur(m, (0, 0), max(1.5, width * .6)), col, .6)
    _blend(img, m, tuple(min(255, int(c * .5 + 128)) for c in col), 1.0)


def sparks(img, x, y, rng, n=8, col=(255, 230, 120), spread=25):
    for _ in range(n):
        a = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(4, spread)
        L = rng.uniform(3, 9)
        p0 = (int(x + math.cos(a) * d), int(y + math.sin(a) * d * .7))
        p1 = (int(p0[0] + math.cos(a) * L), int(p0[1] + math.sin(a) * L * .7))
        cv2.line(img, p0, p1, col, 2, cv2.LINE_AA)


def smoke(img, x, y, rng, n=5, r=14, alpha=.35):
    for _ in range(n):
        cx, cy = x + rng.normal(0, r), y + rng.normal(0, r * .6)
        rr = rng.uniform(r * .5, r * 1.2)
        m = np.zeros(img.shape[:2], np.uint8)
        cv2.circle(m, (int(cx), int(cy)), int(rr), 255, -1, cv2.LINE_AA)
        _blend(img, cv2.GaussianBlur(m, (0, 0), rr * .3), (235, 235, 235), alpha)


def _blend(img, mask, color, alpha):
    from .hud import _blend_mask
    _blend_mask(img, mask, color, alpha)


def outline_layer(layer, px=2, color=(20, 18, 30), strength=.85):
    """Dark outline around rendered figures (premultiplied RGBA uint8): adds a dilated dark rim under the alpha."""
    a = layer[..., 3]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
    d = cv2.dilate(a, k)
    rim = (d.astype(np.float32) - a.astype(np.float32)).clip(0, 255) / 255 * strength
    out = layer.astype(np.float32)
    out[..., :3] += np.array(color, np.float32) * rim[..., None]
    out[..., 3] += 255 * rim
    return out.clip(0, 255).astype(np.uint8)


def motion_blur(layer, dx, dy):
    L = max(1, int(round(math.hypot(dx, dy))))
    if L < 2:
        return layer
    k = np.zeros((2 * L + 1, 2 * L + 1), np.float32)
    for t in np.linspace(-.5, .5, 2 * L + 1):
        k[int(round(L + t * dy)), int(round(L + t * dx))] += 1
    k /= k.sum()
    return cv2.filter2D(layer, -1, k)
