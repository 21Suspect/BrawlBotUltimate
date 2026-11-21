"""Original procedural stand-in figures (skinned glTF with texture + idle/walk/attack/super animations).

They are deliberately NOT copies of any game character: random chibi-style bodies built from primitives
(head, torso, limbs, hats, hair, weapons, backpacks) with random palettes. They exercise exactly the same glTF
path as converted models (skin, joints, texture, animations), so the renderer and dataset tooling can be
developed and tested with them; converted game models can be dropped in instead (render_synth.py --models).

Model space: Y up, figure faces +Z, units = tiles (1 tile = 300 game units).

  python -I standin.py --n 64 --out data/game/models/standins
"""
import argparse
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .fla2 import _Bin, write_glb

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'data' / 'game' / 'models' / 'standins'

BONES = ['root', 'hips', 'spine', 'chest', 'head',
         'L_arm', 'L_fore', 'L_hand', 'R_arm', 'R_fore', 'R_hand',
         'L_leg', 'L_shin', 'L_foot', 'R_leg', 'R_shin', 'R_foot', 'weapon']
PARENT = {'root': None, 'hips': 'root', 'spine': 'hips', 'chest': 'spine', 'head': 'chest',
          'L_arm': 'chest', 'L_fore': 'L_arm', 'L_hand': 'L_fore', 'R_arm': 'chest', 'R_fore': 'R_arm',
          'R_hand': 'R_fore', 'L_leg': 'hips', 'L_shin': 'L_leg', 'L_foot': 'L_shin', 'R_leg': 'hips',
          'R_shin': 'R_leg', 'R_foot': 'R_shin', 'weapon': 'R_hand'}
BI = {b: i for i, b in enumerate(BONES)}


# ---------------------------------------------------------------------------------------------- geometry
def _sphere(rx, ry, rz, n=14, m=10, cut_bottom=None):
    th = np.linspace(0, np.pi, m + 1)
    ph = np.linspace(0, 2 * np.pi, n + 1)
    T, P = np.meshgrid(th, ph, indexing='ij')
    x, y, z = np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)
    pos = np.stack([x * rx, y * ry, z * rz], -1).reshape(-1, 3)
    nrm = np.stack([x / rx, y / ry, z / rz], -1).reshape(-1, 3)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    idx = []
    for i in range(m):
        for j in range(n):
            a, b = i * (n + 1) + j, (i + 1) * (n + 1) + j
            idx += [a, b, a + 1, a + 1, b, b + 1]
    return pos, nrm, np.array(idx)


def _cylinder(r0, r1, h, n=12, caps=True):
    ph = np.linspace(0, 2 * np.pi, n + 1)
    c, s = np.cos(ph), np.sin(ph)
    bot = np.stack([c * r0, np.zeros_like(c), s * r0], -1)
    top = np.stack([c * r1, np.full_like(c, h), s * r1], -1)
    slope = (r0 - r1) / max(h, 1e-6)
    nr = np.stack([c, np.full_like(c, slope), s], -1)
    nr /= np.linalg.norm(nr, axis=1, keepdims=True)
    pos = np.concatenate([bot, top]); nrm = np.concatenate([nr, nr])
    idx = []
    for j in range(n):
        a, b = j, j + n + 1
        idx += [a, a + 1, b, b, a + 1, b + 1]
    idx = list(idx)
    if caps:
        for (ring, y, ny, r) in ((bot, 0.0, -1.0, r0), (top, h, 1.0, r1)):
            if r <= 1e-6:
                continue
            base = len(pos)
            pos = np.concatenate([pos, [[0, y, 0]], ring])
            nrm = np.concatenate([nrm, np.tile([0, ny, 0], (n + 2, 1))])
            for j in range(n):
                idx += [base, base + 1 + j, base + 2 + j] if ny > 0 else [base, base + 2 + j, base + 1 + j]
    return pos, nrm, np.array(idx)


def _box(sx, sy, sz, bevel=0.0):
    pos, nrm, idx = [], [], []
    for ax in range(3):
        for sgn in (-1, 1):
            n = np.zeros(3); n[ax] = sgn
            u = np.zeros(3); u[(ax + 1) % 3] = 1
            v = np.cross(n, u)
            half = np.array([sx, sy, sz]) / 2
            c = n * half
            corners = [c + (a * u * half + b * v * half) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            base = len(pos)
            pos += corners; nrm += [n] * 4
            idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    pos, nrm = np.array(pos), np.array(nrm)
    if bevel:
        nrm = nrm * (1 - bevel) + pos / np.linalg.norm(pos, axis=1, keepdims=True) * bevel
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    return pos, nrm, np.array(idx)


def _xform(part, R=None, t=(0, 0, 0)):
    pos, nrm, idx = part
    if R is not None:
        pos = pos @ R.T; nrm = nrm @ R.T
    return pos + np.asarray(t), nrm, idx


def _rot(axis, deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([[c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
                     [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
                     [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)]])


def _quat(axis, deg):
    a = math.radians(deg) / 2
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.array([x * math.sin(a), y * math.sin(a), z * math.sin(a), math.cos(a)])


def _qmul(a, b):
    x1, y1, z1, w1 = a; x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


# ---------------------------------------------------------------------------------------------- palette
SKIN = [(255, 214, 180), (238, 186, 150), (201, 142, 104), (150, 98, 66), (110, 72, 50),
        (140, 214, 120), (130, 180, 240), (200, 160, 230), (190, 196, 205), (255, 170, 120)]
HAIR = [(40, 30, 25), (90, 55, 30), (230, 190, 90), (210, 60, 40), (240, 240, 245), (60, 70, 200),
        (230, 90, 170), (30, 160, 140), (120, 60, 160), (250, 140, 30)]


def _hsv(h, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _palette(rng):
    h = rng.random()
    scheme = rng.integers(3)
    hs = [h, h + .5, h + .08] if scheme == 0 else ([h, h + .33, h + .66] if scheme == 1 else [h, h + .1, h + .55])
    cols = {'skin': SKIN[rng.integers(len(SKIN))], 'hair': HAIR[rng.integers(len(HAIR))],
            'main': _hsv(hs[0], rng.uniform(.55, .95), rng.uniform(.6, 1.0)),
            'second': _hsv(hs[1], rng.uniform(.4, .9), rng.uniform(.45, .95)),
            'accent': _hsv(hs[2], rng.uniform(.6, 1.0), rng.uniform(.8, 1.0)),
            'dark': _hsv(rng.random(), rng.uniform(0, .4), rng.uniform(.12, .3)),
            'metal': _hsv(rng.random(), rng.uniform(0, .15), rng.uniform(.55, .85)),
            'eye': (25, 20, 30), 'white': (250, 250, 250)}
    return cols


CELLS = ['skin', 'hair', 'main', 'second', 'accent', 'dark', 'metal', 'eye', 'white', 'main_stripe', 'second_dots']


def _atlas(cols, rng, size=128):
    """8x8 cells of 16 px; each part samples the centre of one cell (flat colour with subtle pattern)."""
    img = Image.new('RGB', (size, size), (128, 128, 128))
    d = ImageDraw.Draw(img)
    cs = size // 8
    uv = {}
    for k, name in enumerate(CELLS):
        cx, cy = (k % 8) * cs, (k // 8) * cs
        base = cols.get(name.split('_')[0], (200, 200, 200))
        d.rectangle([cx, cy, cx + cs - 1, cy + cs - 1], fill=base)
        if name == 'main_stripe':
            for yy in range(cy, cy + cs, 4):
                d.line([cx, yy, cx + cs, yy], fill=tuple(int(c * .8) for c in base))
        if name == 'second_dots':
            for yy in range(cy + 2, cy + cs, 5):
                for xx in range(cx + 2, cx + cs, 5):
                    d.point((xx, yy), fill=tuple(min(255, int(c * 1.25)) for c in base))
        uv[name] = ((cx + cs / 2) / size, (cy + cs / 2) / size, (cs * .35) / size)
    arr = np.asarray(img).astype(np.float32)
    arr += rng.normal(0, 3.0, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.SMOOTH)
    return img, uv


# ---------------------------------------------------------------------------------------------- builder
class _Builder:
    def __init__(self, uvmap):
        self.parts = []
        self.uvmap = uvmap

    def add(self, part, bone, cell):
        pos, nrm, idx = part
        u0, v0, r = self.uvmap[cell]
        # planar-ish UV inside the cell from the normal direction (adds a little shading variation)
        uv = np.stack([u0 + nrm[:, 0] * r * .9, v0 + nrm[:, 1] * r * .9], 1)
        self.parts.append((np.asarray(pos, np.float32), np.asarray(nrm, np.float32), uv.astype(np.float32),
                           np.asarray(idx, np.int64), BI[bone]))

    def merged(self):
        P, N, U, I, J = [], [], [], [], []
        off = 0
        for pos, nrm, uv, idx, b in self.parts:
            P.append(pos); N.append(nrm); U.append(uv); I.append(idx + off)
            J.append(np.full(len(pos), b))
            off += len(pos)
        return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(I), np.concatenate(J)


def build_figure(seed):
    """-> dict(gltf=..., bin=..., meta=...) of an original random figure."""
    rng = np.random.default_rng(seed)
    body = ['chibi', 'chibi', 'tank', 'slim', 'blob', 'small'][rng.integers(6)]
    H = {'chibi': 1.65, 'tank': 1.9, 'slim': 1.75, 'blob': 1.55, 'small': 1.35}[body] * rng.uniform(.93, 1.07)
    cols = _palette(rng)
    atlas, uvmap = _atlas(cols, rng)
    B = _Builder(uvmap)
    head_r = H * {'chibi': .23, 'tank': .17, 'slim': .19, 'blob': .2, 'small': .25}[body] * rng.uniform(.92, 1.08)
    leg_len = H * {'chibi': .22, 'tank': .22, 'slim': .3, 'blob': .12, 'small': .2}[body]
    torso_h = H - leg_len - 2 * head_r * .92
    torso_w = H * {'chibi': .17, 'tank': .3, 'slim': .14, 'blob': .27, 'small': .16}[body] * rng.uniform(.9, 1.1)
    hip_y = leg_len + .03 * H
    chest_y = hip_y + torso_h * .45
    neck_y = hip_y + torso_h * .95
    sh_y = hip_y + torso_h * .82
    sh_x = torso_w * .95
    arm_len = torso_h * (.85 if body != 'tank' else 1.0)
    limb_r = H * (.045 if body != 'tank' else .07)
    joints = {'root': (0, 0, 0), 'hips': (0, hip_y, 0), 'spine': (0, hip_y + torso_h * .2, 0),
              'chest': (0, chest_y, 0), 'head': (0, neck_y, 0),
              'L_arm': (sh_x, sh_y, 0), 'L_fore': (sh_x, sh_y - arm_len * .5, 0), 'L_hand': (sh_x, sh_y - arm_len, 0),
              'R_arm': (-sh_x, sh_y, 0), 'R_fore': (-sh_x, sh_y - arm_len * .5, 0), 'R_hand': (-sh_x, sh_y - arm_len, 0),
              'L_leg': (torso_w * .45, hip_y, 0), 'L_shin': (torso_w * .45, hip_y * .5, 0), 'L_foot': (torso_w * .45, .04 * H, 0),
              'R_leg': (-torso_w * .45, hip_y, 0), 'R_shin': (-torso_w * .45, hip_y * .5, 0), 'R_foot': (-torso_w * .45, .04 * H, 0),
              'weapon': (-sh_x, sh_y - arm_len - limb_r, 0.05 * H)}
    J = {k: np.array(v, float) for k, v in joints.items()}
    outfit = 'main_stripe' if rng.random() < .3 else 'main'
    # torso / pelvis
    if body == 'blob':
        B.add(_xform(_sphere(torso_w, torso_h * .62, torso_w * .9), t=(0, hip_y + torso_h * .45, 0)), 'spine', outfit)
    elif body == 'tank':
        B.add(_xform(_box(torso_w * 2, torso_h * .8, torso_w * 1.4, .35), t=(0, hip_y + torso_h * .5, 0)), 'chest', outfit)
        B.add(_xform(_box(torso_w * 1.6, torso_h * .3, torso_w * 1.2, .3), t=(0, hip_y + torso_h * .08, 0)), 'hips', 'second')
    else:
        B.add(_xform(_sphere(torso_w, torso_h * .5, torso_w * .8), t=(0, hip_y + torso_h * .52, 0)), 'chest', outfit)
        B.add(_xform(_sphere(torso_w * .9, torso_h * .28, torso_w * .75), t=(0, hip_y + torso_h * .12, 0)), 'hips', 'second')
    if rng.random() < .6:  # belt
        B.add(_xform(_cylinder(torso_w * .98, torso_w * .98, torso_h * .08, 14), t=(0, hip_y + torso_h * .22, 0)), 'spine', 'dark')
    # head, face
    hc = J['head'] + [0, head_r * .9, 0]
    head_shape = rng.integers(3)
    if head_shape == 2 and body == 'tank':
        B.add(_xform(_box(head_r * 1.8, head_r * 1.7, head_r * 1.7, .5), t=hc), 'head', 'metal' if rng.random() < .5 else 'skin')
    else:
        B.add(_xform(_sphere(head_r, head_r * (.95 if head_shape else 1.05), head_r * .95, 16, 12), t=hc), 'head', 'skin')
    ex, ey, ez = head_r * .38, head_r * .08, head_r * .86
    er = head_r * rng.uniform(.13, .2)
    for sx in (-1, 1):
        B.add(_xform(_sphere(er * .8, er * 1.15, er * .5, 8, 6), t=hc + [sx * ex, ey, ez]), 'head', 'eye')
        B.add(_xform(_sphere(er * .3, er * .3, er * .2, 6, 4), t=hc + [sx * ex + er * .25, ey + er * .45, ez + er * .35]), 'head', 'white')
    # hair / hats
    hat = rng.integers(7)
    top = hc + [0, head_r * .55, 0]
    if hat == 0:  # cap with brim
        B.add(_xform(_sphere(head_r * 1.04, head_r * .7, head_r * 1.02, 14, 6), t=hc + [0, head_r * .25, 0]), 'head', 'accent')
        B.add(_xform(_cylinder(head_r * .75, head_r * .75, head_r * .06, 12), R=_rot([1, 0, 0], 8),
                     t=hc + [0, head_r * .45, head_r * .55]), 'head', 'accent')
    elif hat == 1:  # cone / wizard hat
        B.add(_xform(_cylinder(head_r * 1.15, head_r * 1.15, head_r * .08, 16), t=top - [0, head_r * .2, 0]), 'head', 'second')
        B.add(_xform(_cylinder(head_r * .7, 0.0, head_r * 1.5, 14), R=_rot([1, 0, 1], rng.uniform(-15, 15)), t=top - [0, head_r * .15, 0]), 'head', 'second_dots')
    elif hat == 2:  # spiky hair
        for k in range(int(rng.integers(5, 9))):
            a = rng.uniform(0, 2 * np.pi); el = rng.uniform(20, 70)
            d = np.array([np.cos(a) * np.cos(np.radians(el)), np.sin(np.radians(el)), np.sin(a) * np.cos(np.radians(el)) * .6 - .3])
            Rm = _rot(np.cross([0, 1, 0], d) + [1e-6, 0, 0], np.degrees(np.arccos(np.clip(d[1] / np.linalg.norm(d), -1, 1))))
            B.add(_xform(_cylinder(head_r * .28, 0.0, head_r * .8, 8), R=Rm, t=hc + d * head_r * .6), 'head', 'hair')
        B.add(_xform(_sphere(head_r * 1.03, head_r * .75, head_r * 1.0, 14, 6), t=hc + [0, head_r * .2, -head_r * .1]), 'head', 'hair')
    elif hat == 3:  # helmet
        B.add(_xform(_sphere(head_r * 1.1, head_r * 1.0, head_r * 1.08, 16, 8), t=hc + [0, head_r * .12, -head_r * .05]), 'head', 'metal')
        B.add(_xform(_box(head_r * 1.5, head_r * .25, head_r * .2), t=hc + [0, head_r * .3, head_r * .95]), 'head', 'accent')
    elif hat == 4:  # horns / ears
        for sx in (-1, 1):
            B.add(_xform(_cylinder(head_r * .22, 0.0, head_r * .8, 8), R=_rot([0, 0, 1], -sx * 30), t=hc + [sx * head_r * .6, head_r * .6, 0]), 'head', 'white' if rng.random() < .5 else 'accent')
        B.add(_xform(_sphere(head_r * 1.02, head_r * .7, head_r * 1.0, 14, 6), t=hc + [0, head_r * .25, -head_r * .1]), 'head', 'hair')
    elif hat == 5:  # bob hair
        B.add(_xform(_sphere(head_r * 1.12, head_r * 1.0, head_r * 1.05, 14, 8), t=hc + [0, head_r * .12, -head_r * .2]), 'head', 'hair')
    else:  # bandana / headband
        B.add(_xform(_cylinder(head_r * 1.02, head_r * 1.02, head_r * .22, 14), t=hc + [0, head_r * .25, 0]), 'head', 'accent')
        B.add(_xform(_sphere(head_r * 1.0, head_r * .55, head_r * .98, 14, 6), t=hc + [0, head_r * .42, 0]), 'head', 'hair')
    # arms
    for side, sx in (('L', 1), ('R', -1)):
        a, f_, h_ = J[f'{side}_arm'], J[f'{side}_fore'], J[f'{side}_hand']
        B.add(_xform(_cylinder(limb_r * 1.05, limb_r, a[1] - f_[1], 10), R=_rot([1, 0, 0], 180), t=a), f'{side}_arm',
              'skin' if rng.random() < .4 else 'second')
        B.add(_xform(_cylinder(limb_r, limb_r * .9, f_[1] - h_[1], 10), R=_rot([1, 0, 0], 180), t=f_), f'{side}_fore', 'skin')
        B.add(_xform(_sphere(limb_r * 1.5, limb_r * 1.4, limb_r * 1.4, 10, 8), t=h_ - [0, limb_r * .6, 0]), f'{side}_hand',
              'skin' if rng.random() < .6 else 'dark')
        B.add(_xform(_sphere(limb_r * 1.6, limb_r * 1.3, limb_r * 1.5, 10, 8), t=a), f'{side}_arm', outfit)
    # legs
    for side in ('L', 'R'):
        l, s, ft = J[f'{side}_leg'], J[f'{side}_shin'], J[f'{side}_foot']
        lr = limb_r * (1.25 if body in ('tank', 'blob') else 1.1)
        B.add(_xform(_cylinder(lr, lr * .9, l[1] - s[1], 10), R=_rot([1, 0, 0], 180), t=l), f'{side}_leg', 'second')
        B.add(_xform(_cylinder(lr * .9, lr * .85, s[1] - ft[1], 10), R=_rot([1, 0, 0], 180), t=s), f'{side}_shin',
              'second' if rng.random() < .5 else 'skin')
        B.add(_xform(_box(lr * 2.2, lr * 1.3, lr * 3.2, .4), t=ft + [0, -lr * .1, lr * .5]), f'{side}_foot', 'dark')
    # weapon
    wkind = int(rng.integers(6))
    w0 = J['weapon']
    wcol = 'metal' if rng.random() < .5 else 'accent'
    if wkind == 0:  # blaster
        B.add(_xform(_box(limb_r * 2.2, limb_r * 2.5, H * .28, .3), t=w0 + [0, 0, H * .1]), 'weapon', 'dark')
        B.add(_xform(_cylinder(limb_r * .7, limb_r * .7, H * .2, 10), R=_rot([1, 0, 0], 90), t=w0 + [0, limb_r * .4, H * .22]), 'weapon', wcol)
    elif wkind == 1:  # staff
        B.add(_xform(_cylinder(limb_r * .55, limb_r * .55, H * .75, 8), t=w0 - [0, H * .3, 0]), 'weapon', 'dark')
        B.add(_xform(_sphere(limb_r * 2, limb_r * 2, limb_r * 2, 10, 8), t=w0 + [0, H * .47, 0]), 'weapon', 'accent')
    elif wkind == 2:  # sword
        B.add(_xform(_box(limb_r * .8, H * .5, limb_r * 2.2, .2), R=_rot([1, 0, 0], 70), t=w0 + [0, H * .08, H * .2]), 'weapon', 'metal')
    elif wkind == 3:  # launcher tube on shoulder
        B.add(_xform(_cylinder(limb_r * 1.6, limb_r * 1.6, H * .5, 12), R=_rot([1, 0, 0], 90), t=w0 + [0, limb_r * 2, -H * .1]), 'weapon', wcol)
    elif wkind == 4:  # shield
        B.add(_xform(_cylinder(H * .17, H * .17, limb_r * .8, 14), R=_rot([0, 0, 1], 90), t=w0 + [-limb_r, 0, H * .02]), 'weapon', wcol)
    else:  # gauntlet / bare hands
        B.add(_xform(_sphere(limb_r * 2.3, limb_r * 2.1, limb_r * 2.3, 10, 8), t=w0), 'weapon', 'accent')
    if rng.random() < .45:  # backpack / tank
        B.add(_xform(_box(torso_w * 1.2, torso_h * .55, torso_w * .6, .4), t=(0, chest_y + torso_h * .05, -torso_w * .85)), 'chest',
              'second_dots' if rng.random() < .5 else 'metal')
    if rng.random() < .25:  # cape
        B.add(_xform(_box(torso_w * 1.8, torso_h * .9, limb_r * .5), R=_rot([1, 0, 0], -12),
                     t=(0, chest_y - torso_h * .1, -torso_w * .95)), 'chest', 'accent')

    pos, nrm, uv, idx, jnt = B.merged()
    scale = rng.uniform(.95, 1.05)
    return _to_gltf(pos * scale, nrm, uv, idx, jnt, {k: v * scale for k, v in J.items()}, atlas,
                    dict(seed=int(seed), body=body, height_tiles=float(H * scale), weapon=wkind, hat=int(hat)), rng)


# ---------------------------------------------------------------------------------------------- animation
def _anims(J, rng, H):
    """-> {name: (times, {bone: (rot quats (n,4), trans (n,3) or None)})}"""
    out = {}
    X, Y, Z = [1, 0, 0], [0, 1, 0], [0, 0, 1]

    def mk(n, dur, fn):
        ts = np.linspace(0, dur, n)
        tracks = {}
        for i, t in enumerate(ts):
            ph = t / dur * 2 * np.pi
            for bone, (q, tr) in fn(ph, t).items():
                tracks.setdefault(bone, ([], []))
                tracks[bone][0].append(q)
                tracks[bone][1].append(tr)
        res = {}
        for b, (qs, trs) in tracks.items():
            res[b] = (np.array(qs), None if trs[0] is None else np.array(trs))
        return ts, res

    hips0 = J['hips'] - J['root']
    sw = rng.uniform(.8, 1.2)

    def idle(ph, t):
        bob = math.sin(ph) * .012 * H
        return {'hips': (_quat(Y, 0), hips0 + [0, bob, 0]),
                'chest': (_quat(X, 2 * math.sin(ph)), None),
                'head': (_quat(Z, 2 * math.sin(ph + 1)), None),
                'L_arm': (_quat(Z, 12 + 3 * math.sin(ph)), None), 'R_arm': (_quat(Z, -12 - 3 * math.sin(ph)), None),
                'R_fore': (_quat(X, -35), None), 'L_fore': (_quat(X, -15), None)}

    def walk(ph, t):
        s = math.sin(ph)
        bob = abs(math.cos(ph)) * .03 * H
        return {'hips': (_quat(Y, 6 * s), hips0 + [0, bob, 0]),
                'spine': (_quat(X, 8), None),
                'chest': (_quat(Y, -8 * s), None),
                'L_leg': (_quat(X, 35 * s * sw), None), 'R_leg': (_quat(X, -35 * s * sw), None),
                'L_shin': (_quat(X, -max(0, -s) * 45), None), 'R_shin': (_quat(X, -max(0, s) * 45), None),
                'L_arm': (_qmul(_quat(Z, 10), _quat(X, -30 * s)), None), 'R_arm': (_qmul(_quat(Z, -10), _quat(X, 30 * s)), None),
                'R_fore': (_quat(X, -40), None), 'L_fore': (_quat(X, -25), None)}

    def attack(ph, t):
        k = min(1.0, t / .1)                       # raise
        rec = math.exp(-((t - .14) / .05) ** 2)    # recoil pulse
        return {'hips': (_quat(Y, 0), hips0),
                'chest': (_quat(Y, -15 * k), None),
                'R_arm': (_qmul(_quat(Z, -5), _quat(X, -80 * k + 15 * rec)), None),
                'R_fore': (_quat(X, -10 * k), None),
                'L_arm': (_quat(Z, 20), None), 'L_fore': (_quat(X, -30), None)}

    def superm(ph, t):
        up = math.sin(min(1.0, t / .5) * math.pi)
        return {'hips': (_quat(Y, 0), hips0 + [0, up * .15 * H, 0]),
                'chest': (_quat(X, -15 * up), None),
                'L_arm': (_quat(Z, 120 * up + 10), None), 'R_arm': (_quat(Z, -120 * up - 10), None),
                'L_leg': (_quat(X, 25 * up), None), 'R_leg': (_quat(X, -10 * up), None)}

    out['idle'] = mk(31, 1.0, idle)
    out['walk'] = mk(19, .6, walk)
    out['attack'] = mk(13, .4, attack)
    out['super'] = mk(22, .7, superm)
    return out


def _to_gltf(pos, nrm, uv, idx, jnt, J, atlas, meta, rng):
    B = _Bin()
    buf = io.BytesIO()
    atlas.save(buf, 'PNG')
    png = buf.getvalue()
    bv_img = len(B.views)
    B.add(np.frombuffer(png, np.uint8), 5121, 'SCALAR'); B.accessors.pop()
    joints4 = np.zeros((len(pos), 4), np.uint16); joints4[:, 0] = jnt
    w4 = np.zeros((len(pos), 4), np.float32); w4[:, 0] = 1
    prim = {'attributes': {'POSITION': B.add(pos.astype(np.float32), 5126, 'VEC3', 34962, minmax=True),
                           'NORMAL': B.add(nrm.astype(np.float32), 5126, 'VEC3', 34962),
                           'TEXCOORD_0': B.add(uv.astype(np.float32), 5126, 'VEC2', 34962),
                           'JOINTS_0': B.add(joints4, 5123, 'VEC4', 34962),
                           'WEIGHTS_0': B.add(w4, 5126, 'VEC4', 34962)},
            'indices': B.add(idx.astype(np.uint32), 5125, 'SCALAR', 34963), 'material': 0}
    nodes = []
    for b in BONES:
        p = PARENT[b]
        t = J[b] - (J[p] if p else 0)
        nodes.append({'name': b, 'translation': [float(x) for x in t]})
    for i, b in enumerate(BONES):
        ch = [j for j, c in enumerate(BONES) if PARENT[c] == b]
        if ch:
            nodes[i]['children'] = ch
    ibm = np.stack([np.linalg.inv(np.block([[np.eye(3), J[b][:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])).T
                    for b in BONES]).astype(np.float32)
    mesh_node = len(nodes)
    nodes.append({'name': 'figure_mesh', 'mesh': 0, 'skin': 0})
    gl = {'asset': {'version': '2.0', 'generator': 'BrawlBot models3d/standin.py (original procedural figure)'},
          'scene': 0, 'scenes': [{'nodes': [0, mesh_node]}], 'nodes': nodes,
          'meshes': [{'name': 'figure', 'primitives': [prim]}],
          'skins': [{'joints': list(range(len(BONES))), 'inverseBindMatrices': B.add(ibm.reshape(-1, 16), 5126, 'MAT4'), 'skeleton': 0}],
          'materials': [{'name': 'figure', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0, 'roughnessFactor': 1}}],
          'textures': [{'source': 0, 'sampler': 0}], 'images': [{'bufferView': bv_img, 'mimeType': 'image/png'}],
          'samplers': [{'magFilter': 9729, 'minFilter': 9729, 'wrapS': 33071, 'wrapT': 33071}],
          'animations': [], 'extras': meta}
    for name, (ts, tracks) in _anims(J, rng, meta['height_tiles']).items():
        ta = B.add(ts.astype(np.float32), 5126, 'SCALAR', minmax=True)
        an = {'name': name, 'channels': [], 'samplers': []}
        for bone, (q, tr) in tracks.items():
            an['samplers'].append({'input': ta, 'output': B.add(q.astype(np.float32), 5126, 'VEC4'), 'interpolation': 'LINEAR'})
            an['channels'].append({'sampler': len(an['samplers']) - 1, 'target': {'node': BI[bone], 'path': 'rotation'}})
            if tr is not None:
                an['samplers'].append({'input': ta, 'output': B.add(tr.astype(np.float32), 5126, 'VEC3'), 'interpolation': 'LINEAR'})
                an['channels'].append({'sampler': len(an['samplers']) - 1, 'target': {'node': BI[bone], 'path': 'translation'}})
        gl['animations'].append(an)
    blob = B.blob()
    gl['buffers'] = [{'byteLength': len(blob)}]
    gl['bufferViews'] = B.views
    gl['accessors'] = B.accessors
    return dict(gltf=gl, bin=blob, meta=meta)


def make(n=48, out=DEFAULT_OUT, seed0=1000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for k in range(n):
        f = build_figure(seed0 + k)
        p = out / f'standin_{seed0 + k:05d}.glb'
        write_glb(f['gltf'], f['bin'], p)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    ap.add_argument('--seed', type=int, default=1000)
    a = ap.parse_args()
    ps = make(a.n, a.out, a.seed)
    print(len(ps), 'figures ->', a.out)


if __name__ == '__main__':
    main()
