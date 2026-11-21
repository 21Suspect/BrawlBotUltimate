"""In-game UI drawn the way the game draws it (measured on real 1448x664 frames):

  * ground ring under each figure (world circle, projected): me green, mates cyan, enemies red;
    radius 0.735 tiles (others) / 0.87 tiles (me) -> rx ~34 / 41 px, ry ~23 / 27 px as in logs/trainset labels
  * others: white name (dark outline) above, white HP number (dark outline) sitting on the team-coloured
    health bar (0.042 W wide); bar centre 2.62 tiles above the feet (69 px at the top .. 81 px at the bottom)
  * me: green name (its centre is the tracker's bar_y, 3.95 tiles above the feet), green HP bar with the
    number inside, orange ammo bar (3 segments) below
  * blob shadow under figures, spawn-protection bubble, static HUD (score boxes, timer, joystick, buttons)

Images are RGB uint8 numpy arrays (H, W, 3). All positions in pixels of the 1448x664 frame.
"""
import random
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1448, 664
BAR_H_TILES = 2.62          # bar centre above the feet (others)
ME_NAME_H_TILES = 3.95      # name centre above the feet (me)
RING_R = {'me': .87, 'mate': .735, 'enemy': .735}
COL = {'me': (96, 226, 62), 'mate': (44, 214, 246), 'enemy': (226, 52, 64)}
RING_COL = {'me': (92, 232, 72), 'mate': (84, 200, 236), 'enemy': (240, 66, 66)}
NAME_COL = {'me': (70, 236, 48), 'mate': (235, 250, 255), 'enemy': (255, 235, 235)}
OUTLINE = (16, 18, 30)
FONT_CANDIDATES = ['/Library/Fonts/SF-Compact-Rounded-Black.otf', '/Library/Fonts/SF-Compact-Rounded-Heavy.otf',
                   '/System/Library/Fonts/Supplemental/Arial Rounded Bold.ttf',
                   '/System/Library/Fonts/Supplemental/Arial Black.ttf']


@lru_cache(maxsize=32)
def font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def text(img, s, center, size, fill, outline=OUTLINE, stroke=2, alpha=1.0):
    """Draw outlined text centred at `center` (x, y) onto img (in place). Returns the text box (x0,y0,x1,y1)."""
    f = font(size)
    x0, y0, x1, y1 = f.getbbox(s, stroke_width=stroke)
    w, h = x1 - x0, y1 - y0
    cx, cy = center
    px, py = int(round(cx - w / 2)), int(round(cy - h / 2))
    X0, Y0 = max(0, px), max(0, py)
    X1, Y1 = min(img.shape[1], px + w), min(img.shape[0], py + h)
    if X1 <= X0 or Y1 <= Y0:
        return (px, py, px + w, py + h)
    layer = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((-x0, -y0), s, font=f, fill=fill + (255,), stroke_width=stroke, stroke_fill=outline + (255,))
    la = np.asarray(layer)[Y0 - py:Y1 - py, X0 - px:X1 - px].astype(np.float32)
    a = la[..., 3:4] / 255.0 * alpha
    reg = img[Y0:Y1, X0:X1].astype(np.float32)
    img[Y0:Y1, X0:X1] = np.clip(reg * (1 - a) + la[..., :3] * a, 0, 255).astype(np.uint8)
    return (px, py, px + w, py + h)


def _blend_mask(img, mask, color, alpha):
    x, y, w, h = cv2.boundingRect(mask)          # blend only where the mask is set (full-frame blends are slow)
    if w == 0 or h == 0:
        return
    a = (mask[y:y + h, x:x + w].astype(np.float32) / 255.0 * alpha)[..., None]
    reg = img[y:y + h, x:x + w].astype(np.float32)
    img[y:y + h, x:x + w] = np.clip(reg * (1 - a) + np.array(color, np.float32) * a, 0, 255).astype(np.uint8)


def ground_ellipse(cam, xy, r, anchor=(0, 0), n=48):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.c_[xy[0] + r * np.cos(t), xy[1] + r * np.sin(t), np.zeros(n)]
    uv, _ = cam.project(P, anchor)
    return uv


def ring(img, cam, xy, kind, anchor=(0, 0), alpha=1.0, r=None):
    """Team ring on the ground: translucent disc + bright rim. Returns (cx, cy, rx, ry) in px."""
    r = r or RING_R[kind]
    poly = ground_ellipse(cam, xy, r, anchor)
    inner = ground_ellipse(cam, xy, r * .82, anchor)
    col = RING_COL[kind]
    x0, y0 = np.floor(poly.min(0)).astype(int) - 3
    x1, y1 = np.ceil(poly.max(0)).astype(int) + 3
    if x1 < 0 or y1 < 0 or x0 >= img.shape[1] or y0 >= img.shape[0]:
        c = poly.mean(0)
        return c[0], c[1], (poly[:, 0].max() - poly[:, 0].min()) / 2, (poly[:, 1].max() - poly[:, 1].min()) / 2
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    mi = np.zeros_like(m)
    cv2.fillPoly(mi, [np.round(inner * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    rim = cv2.subtract(m, mi)
    _blend_mask(img, mi, col, .22 * alpha)
    _blend_mask(img, rim, tuple(min(255, int(c * 1.15) + 20) for c in col), .85 * alpha)
    c = poly.mean(0)
    return float(c[0]), float(c[1]), float((poly[:, 0].max() - poly[:, 0].min()) / 2), float((poly[:, 1].max() - poly[:, 1].min()) / 2)


def shadow(img, cam, xy, r, anchor=(0, 0), strength=.35):
    poly = ground_ellipse(cam, xy, r, anchor)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(poly * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
    m = cv2.GaussianBlur(m, (0, 0), 3)
    _blend_mask(img, m, (10, 25, 20), strength)


def _rrect(img, x0, y0, x1, y1, color, radius=3, alpha=1.0):
    m = np.zeros(img.shape[:2], np.uint8)
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    r = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(m, (x0 + r, y0), (x1 - r, y1), 255, -1)
    cv2.rectangle(m, (x0, y0 + r), (x1, y1 - r), 255, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    _blend_mask(img, m, color, alpha)


def bar(img, cx, cy, w, h, frac, color, alpha=1.0):
    """Health bar: dark outline, dark empty part, coloured fill with a light top highlight."""
    x0, x1 = cx - w / 2, cx + w / 2
    y0, y1 = cy - h / 2, cy + h / 2
    _rrect(img, x0 - 2, y0 - 2, x1 + 2, y1 + 2, OUTLINE, 4, alpha)
    _rrect(img, x0, y0, x1, y1, (52, 44, 66), 3, alpha)
    fx = x0 + max(0.0, min(1.0, frac)) * w
    if fx > x0 + 1:
        _rrect(img, x0, y0, fx, y1, color, 3, alpha)
        hl = tuple(min(255, int(c * .55 + 255 * .45)) for c in color)
        _rrect(img, x0 + 1, y0 + 1, fx - 1, y0 + max(2, h * .35), hl, 2, alpha * .9)
        dk = tuple(int(c * .7) for c in color)
        _rrect(img, x0 + 1, y1 - max(2, h * .25), fx - 1, y1, dk, 1, alpha * .8)


def figure_ui(img, cam, xy, kind, name, hp, hp_frac, anchor=(0, 0), ammo=None, alpha=1.0, shield_icon=None):
    """Name, HP number and bar above the figure standing at ground point xy. Returns label info:
    dict(bar_x, bar_y) in px with the tracker's convention (others: bar centre; me: name centre)."""
    if kind == 'me':
        (nx, ny), = cam.project([[xy[0], xy[1], ME_NAME_H_TILES]], anchor)[0]
        bw, bh = .047 * W, 13
        text(img, name, (nx, ny), 17, NAME_COL['me'], alpha=alpha)
        by = ny + 19
        bar(img, nx, by, bw, bh, hp_frac, COL['me'], alpha)
        text(img, str(hp), (nx, by - 1), 15, (255, 255, 255), stroke=2, alpha=alpha)
        if ammo is not None:
            ay = by + 13
            n_seg = 3
            seg_w = (bw - 2 * 2) / n_seg
            _rrect(img, nx - bw / 2 - 2, ay - 4.5, nx + bw / 2 + 2, ay + 4.5, OUTLINE, 3, alpha)
            for k in range(n_seg):
                sx0 = nx - bw / 2 + k * (seg_w + 2)
                fill = max(0.0, min(1.0, ammo - k))
                _rrect(img, sx0, ay - 2.5, sx0 + seg_w, ay + 2.5, (70, 50, 60), 1, alpha)
                if fill > 0:
                    _rrect(img, sx0, ay - 2.5, sx0 + seg_w * fill, ay + 2.5, (226, 112, 40), 1, alpha)
        return dict(bar_x=float(nx), bar_y=float(ny))
    (bx, by), = cam.project([[xy[0], xy[1], BAR_H_TILES]], anchor)[0]
    bw, bh = .042 * W, 8
    bar(img, bx, by, bw, bh, hp_frac, COL[kind], alpha)
    if shield_icon:  # small badge left of the bar: dark navy rim, light core (the bar keeps its dark left edge)
        _rrect(img, bx - bw / 2 - 15, by - 7, bx - bw / 2 - 3, by + 7, (18, 28, 70), 4, alpha)
        _rrect(img, bx - bw / 2 - 12, by - 4, bx - bw / 2 - 6, by + 4, (200, 215, 250), 2, alpha)
    text(img, str(hp), (bx, by - 7), 15, (255, 255, 255), stroke=2, alpha=alpha)
    if name:
        text(img, name, (bx, by - 22), 13, NAME_COL[kind], stroke=2, alpha=alpha)
    return dict(bar_x=float(bx), bar_y=float(by))


def spawn_bubble(img, cam, xy, anchor=(0, 0), height=1.9, alpha=.6):
    """White translucent protection bubble (after respawn)."""
    (cx, cy), = cam.project([[xy[0], xy[1], height * .45]], anchor)[0]
    (_, top), = cam.project([[xy[0], xy[1], height * 1.05]], anchor)[0]
    r = max(20.0, cy - top)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(m, (int(cx), int(cy)), int(r), 255, -1, cv2.LINE_AA)
    _blend_mask(img, m, (235, 245, 255), .18 * alpha)
    m2 = np.zeros_like(m)
    cv2.circle(m2, (int(cx), int(cy)), int(r), 255, 3, cv2.LINE_AA)
    _blend_mask(img, cv2.GaussianBlur(m2, (0, 0), 1.5), (255, 255, 255), .9 * alpha)


# ---------------------------------------------------------------------------------------------- names / values
_SYL = ['ka', 'zu', 'mi', 'ro', 'pex', 'dar', 'lo', 'nix', 'vo', 'tal', 'gri', 'mo', 'sha', 'ben', 'rik', 'xx', 'el',
        'ty', 'qu', 'fa', 'jo', 'lu', 'zor', 'kai', 'bo', 'ste', 'an', 'ul', 'pro', 'yt']


def random_name(rng=random):
    k = rng.random()
    if k < .55:
        s = ''.join(rng.choice(_SYL) for _ in range(rng.randint(2, 4)))
        s = s.capitalize() if rng.random() < .6 else s
    elif k < .8:
        s = rng.choice(['Mr_', 'xX', 'The', 'Pro', 'King', 'Dr', '']) + ''.join(rng.choice(_SYL) for _ in range(2)).capitalize()
    else:
        s = ''.join(rng.choice(_SYL) for _ in range(2)).upper()
    if rng.random() < .45:
        s += str(rng.randint(1, 9999))
    if rng.random() < .08:
        s += rng.choice(['$$', '!!', '<3', '~'])
    return s[:15]


def random_hp(rng=random):
    mx = rng.choice([3200, 3600, 4000, 4400, 5000, 5600, 6000, 6800, 7400, 8000, 9000, 10000, 11000, 12000])
    k = rng.random()          # real fights: most figures near full health, few nearly dead
    frac = 1.0 if k < .45 else (rng.uniform(.6, 1.0) if k < .8 else rng.uniform(.05, .6))
    return int(round(mx * frac / 10) * 10), frac


# ---------------------------------------------------------------------------------------------- static HUD
HUD_ZONES = ((.147, .783, .085), (.854, .657, .075), (.811, .889, .04), (.738, .753, .04), (.678, .886, .04))


def static_hud(img, score=(0, 0), timer='2:30', super_charge=0.0, gadget=True, hyper=False, joystick=None,
               aim=None, alpha=1.0):
    """Score boxes (top left blue / top right red), match timer, movement joystick, attack/super/gadget/
    hypercharge buttons; positions from the tracker's HUD_ZONES (fractions of the frame)."""
    h, w = img.shape[:2]
    # score boxes
    for side, col, val in (('L', (32, 70, 170), score[0]), ('R', (150, 22, 40), score[1])):
        x0 = 30 if side == 'L' else w - 170
        _rrect(img, x0, 14, x0 + 140, 58, OUTLINE, 10, .85 * alpha)
        _rrect(img, x0 + 3, 17, x0 + 137, 55, col, 9, .95 * alpha)
        bx = x0 + 28 if side == 'L' else x0 + 112
        cv2.circle(img, (bx, 36), 17, (240, 240, 245), -1, cv2.LINE_AA)
        cv2.circle(img, (bx, 36), 17, OUTLINE, 2, cv2.LINE_AA)
        cv2.circle(img, (bx, 36), 6, (30, 30, 40), -1, cv2.LINE_AA)
        text(img, str(val), (x0 + 100 if side == 'L' else x0 + 40, 35), 26, (255, 255, 255), stroke=2, alpha=alpha)
    # timer
    _rrect(img, w / 2 - 50, 18, w / 2 + 50, 50, (20, 22, 40), 12, .55 * alpha)
    text(img, timer, (w / 2, 33), 22, (255, 255, 255), stroke=2, alpha=alpha)
    # joystick (left): base ring + knob
    jx, jy, jr = HUD_ZONES[0][0] * w, HUD_ZONES[0][1] * h, HUD_ZONES[0][2] * w
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(m, (int(jx), int(jy)), int(jr * .9), 255, -1, cv2.LINE_AA)
    _blend_mask(img, m, (60, 80, 150), .22 * alpha)
    kx, ky = (jx, jy) if joystick is None else (jx + joystick[0] * jr * .55, jy + joystick[1] * jr * .55)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(m, (int(kx), int(ky)), int(jr * .45), 255, -1, cv2.LINE_AA)
    _blend_mask(img, m, (70, 100, 190), .55 * alpha)
    # attack button (right, big, red-orange)
    ax, ay, ar = HUD_ZONES[1][0] * w, HUD_ZONES[1][1] * h, HUD_ZONES[1][2] * w
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(m, (int(ax), int(ay)), int(ar * .95), 255, -1, cv2.LINE_AA)
    _blend_mask(img, m, (220, 80, 60), .28 * alpha)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(m, (int(ax), int(ay)), int(ar * .42), 255, -1, cv2.LINE_AA)
    _blend_mask(img, m, (230, 120, 90), .55 * alpha)
    # super button: green when charged, grey with a yellow charge arc otherwise
    sx, sy, sr = HUD_ZONES[2][0] * w, HUD_ZONES[2][1] * h, HUD_ZONES[2][2] * w
    cv2.circle(img, (int(sx), int(sy)), int(sr * 1.12), OUTLINE, -1, cv2.LINE_AA)
    cv2.circle(img, (int(sx), int(sy)), int(sr), (60, 196, 60) if super_charge >= 1 else (96, 100, 112), -1, cv2.LINE_AA)
    if 0 < super_charge < 1:
        cv2.ellipse(img, (int(sx), int(sy)), (int(sr), int(sr)), -90, 0, 360 * super_charge, (250, 200, 40), 5, cv2.LINE_AA)
    cv2.circle(img, (int(sx), int(sy)), int(sr * .45), (230, 240, 230), 3, cv2.LINE_AA)
    # gadget button: blue disc, white plus, yellow rim
    if gadget:
        gx, gy, gr = HUD_ZONES[3][0] * w, HUD_ZONES[3][1] * h, HUD_ZONES[3][2] * w
        cv2.circle(img, (int(gx), int(gy)), int(gr * 1.08), (250, 190, 40), -1, cv2.LINE_AA)
        cv2.circle(img, (int(gx), int(gy)), int(gr * .9), (40, 80, 170), -1, cv2.LINE_AA)
        a = int(gr * .45)
        cv2.line(img, (int(gx) - a, int(gy)), (int(gx) + a, int(gy)), (235, 240, 255), 7, cv2.LINE_AA)
        cv2.line(img, (int(gx), int(gy) - a), (int(gx), int(gy) + a), (235, 240, 255), 7, cv2.LINE_AA)
    if hyper:
        hx, hy, hr = HUD_ZONES[4][0] * w, HUD_ZONES[4][1] * h, HUD_ZONES[4][2] * w
        cv2.circle(img, (int(hx), int(hy)), int(hr * 1.05), OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(img, (int(hx), int(hy)), int(hr * .92), (160, 70, 220), -1, cv2.LINE_AA)
    return img
